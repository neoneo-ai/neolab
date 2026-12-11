"""流式基座 + 常驻体积估计（零 GPU）：`attach_streamed_groups` 的挂钩与 CPU 前向正确性、
`remove_streaming` 卸钩、`estimate_resident_bytes` 的字节账（直挂档 ≈ 存储字节、bf16 档按
dtype 宽折算每参数 2 字节：plain bf16 件不翻倍、fp32 减半、1 字节码件 ×2）。

真实设备搬运（CPU↔GPU）与 int8 直挂 QT 的逐位对账要真卡，归 GPU 验收
（reports/ 的流式档实测），不在 fast lane。这里只钉住家族中立的接线逻辑与估计口径。

预取档（`prefetch=True` / `NEO_STREAM_PREFETCH=1`）：非 CUDA 目标退同步路径（CPU 件钉回退
契约）；双流机制的逐位一致要真卡，`gpu` 件在真卡上跑常驻/同步/预取三跑对拍。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from neolab.quant.size import estimate_resident_bytes  # noqa: E402
from neolab.quant.streaming import (attach_streamed_groups, place_streaming,  # noqa: E402
                                    remove_streaming)


class _Tiny(nn.Module):
    """三块流式 + 入口/出口常驻小块的最小 DiT 替身（带根挂参数/buffer，Z-Image 同款形）。"""

    def __init__(self, nb=3):
        super().__init__()
        self.first = nn.Linear(8, 8)
        self.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(nb))
        self.last = nn.Linear(8, 8)
        self.pad_token = nn.Parameter(torch.ones(8))          # 根挂 Parameter
        self.register_buffer("freqs", torch.arange(4.0))      # 根挂 buffer

    def forward(self, x):
        x = self.first(x)
        for b in self.blocks:
            x = b(x)
        return self.last(x) + self.pad_token   # 根挂参数进前向；freqs 只验搬运循环


def test_attach_returns_two_handles_per_group():
    m = _Tiny(3)
    handles = attach_streamed_groups(list(m.blocks), device="cpu", buffer_device="cpu")
    assert len(handles) == 6          # 3 组 × (forward_pre + forward)
    remove_streaming(handles)          # 卸钩不炸


def test_streaming_forward_matches_resident_on_cpu():
    """挂钩子不改数值路径：同权重的流式模型与常驻模型前向逐位一致（CPU 上搬运是 no-op，
    这条钉的是 hook 不污染计算；真实设备搬运的逐位一致归 GPU 验收）。"""
    torch.manual_seed(0)
    a, b = _Tiny(3), _Tiny(3)
    b.load_state_dict(a.state_dict())
    attach_streamed_groups(list(b.blocks), device="cpu", buffer_device="cpu")
    x = torch.randn(2, 8)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    assert torch.equal(ya, yb)


def test_place_streaming_hooks_blocks_and_keeps_forward_identical():
    """`place_streaming`：点名的 ModuleList 逐块挂钩（每块 2 个 handle），其余直接子模块
    + 根挂参数/buffer 走常驻安置；数值路径零改动（同权重前向逐位一致，CPU 上搬运是 no-op）。"""
    torch.manual_seed(0)
    a = _Tiny(3)
    b = _Tiny(3)
    b.load_state_dict(a.state_dict())
    handles = place_streaming(b, "cpu", ("blocks",))
    assert len(handles) == 6                  # 3 块 × (forward_pre + forward)
    x = torch.randn(2, 8)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    assert torch.equal(ya, yb)
    # 根挂参数/buffer 被安置循环碰到但值不变（CPU 上 .to("cpu") 是 no-op）
    assert torch.equal(b.pad_token, a.pad_token)
    assert torch.equal(b.freqs, a.freqs)
    remove_streaming(handles)


def test_place_streaming_single_module_attr():
    """`stream_attrs` 点名的不是 ModuleList 而是单模块（TE 的视觉塔形）：整模块一组。"""
    m = _Tiny(2)
    handles = place_streaming(m, "cpu", ("first",))
    assert len(handles) == 2                  # 单组 × 2
    remove_streaming(handles)


def test_prefetch_on_cpu_degrades_to_sync_path():
    """预取只对 CUDA 目标有意义（非 CUDA 搬运是 no-op）：显式参数在 CPU 上退同步路径，
    handle 契约不变（每组 2 个）、数值路径不变——优化开关的失手模式是"没提速"，不是"算错"。"""
    torch.manual_seed(0)
    a, b = _Tiny(3), _Tiny(3)
    b.load_state_dict(a.state_dict())
    handles = attach_streamed_groups(list(b.blocks), device="cpu", buffer_device="cpu",
                                     prefetch=True)
    assert len(handles) == 6
    x = torch.randn(2, 8)
    with torch.no_grad():
        assert torch.equal(a(x), b(x))
    remove_streaming(handles)


def test_prefetch_env_switch_ignored_without_cuda(monkeypatch):
    """`NEO_STREAM_PREFETCH=1` 在无 CUDA 的环境同样退同步路径（验证口径与
    `NEO_<ROLE>_STREAM` 一致：开关只影响搬运策略，不影响接线契约）。"""
    monkeypatch.setenv("NEO_STREAM_PREFETCH", "1")
    torch.manual_seed(0)
    a, b = _Tiny(3), _Tiny(3)
    b.load_state_dict(a.state_dict())
    handles = place_streaming(b, "cpu", ("blocks",))     # 不给显式参数：环境开关说了算
    assert len(handles) == 6
    x = torch.randn(2, 8)
    with torch.no_grad():
        assert torch.equal(a(x), b(x))
    remove_streaming(handles)


@pytest.mark.gpu
def test_prefetch_streaming_matches_sync_and_resident_on_cuda():
    """预取档 GPU 逐位对拍（纯搬运优化契约）：同权重下常驻 / 同步流式 / 预取流式三跑、
    各连发两遍（第一遍冷 staging，第二遍 pinned 复用 + 上一遍滞留 event 的消费路径），
    输出逐位一致。真卡才跑得了（双流 + pinned + event 全在 CUDA 侧）。"""
    torch.manual_seed(0)
    ref = _Tiny(4)
    sd = {k: v.clone() for k, v in ref.state_dict().items()}
    ref.cuda()
    x = torch.randn(2, 8, device="cuda")
    with torch.no_grad():
        resident = [ref(x) for _ in range(2)]

    for mode, attach in (("sync", lambda m: place_streaming(m, "cuda", ("blocks",))),
                         ("prefetch", lambda m: place_streaming(m, "cuda", ("blocks",),
                                                                prefetch=True))):
        m = _Tiny(4)
        m.load_state_dict(sd)
        handles = attach(m)
        with torch.no_grad():
            outs = [m(x) for _ in range(2)]
        remove_streaming(handles)
        for i in range(2):
            assert torch.equal(outs[i], resident[i]), f"{mode} 第 {i} 遍与常驻不一致"


@pytest.mark.gpu
def test_prefetch_env_switch_drives_cuda_path(monkeypatch):
    """`NEO_STREAM_PREFETCH=1` 在真卡上走预取路径（不给显式参数）：数值与常驻逐位同。"""
    monkeypatch.setenv("NEO_STREAM_PREFETCH", "1")
    torch.manual_seed(0)
    ref = _Tiny(3)
    sd = {k: v.clone() for k, v in ref.state_dict().items()}
    ref.cuda()
    x = torch.randn(2, 8, device="cuda")
    with torch.no_grad():
        expect = ref(x)
    m = _Tiny(3)
    m.load_state_dict(sd)
    handles = place_streaming(m, "cuda", ("blocks",))
    with torch.no_grad():
        assert torch.equal(m(x), expect)
    remove_streaming(handles)


def test_estimate_resident_bytes_scales_with_tier(tmp_path):
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"w0": torch.zeros(100, dtype=torch.bfloat16),    # 200 B
               "w1": torch.zeros(50, dtype=torch.bfloat16)},    # 100 B
              str(p))
    # 存储 300 B：直挂档（int8/fp8/...）≈ 存储字节；bf16 档 = 参数量 × 2 B——
    # plain bf16 件本来就是 2 B/参，不翻倍（翻倍会让 24G 卡的 plain 件误降档）
    assert estimate_resident_bytes(p, "int8") == 300
    assert estimate_resident_bytes(p, "fp8") == 300
    assert estimate_resident_bytes(p, "bf16") == 300


def test_estimate_bf16_tier_rescales_by_dtype(tmp_path):
    """bf16 档按 header dtype 折算：fp32 件减半（4 B/参 → 2 B/参），1 字节码件 ×2。"""
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"f32": torch.zeros(100, dtype=torch.float32),    # 400 B → bf16 档 200 B
               "i8": torch.zeros(100, dtype=torch.int8)},       # 100 B → bf16 档 200 B
              str(p))
    assert estimate_resident_bytes(p, "bf16") == 400
    assert estimate_resident_bytes(p, "int8") == 500            # 直挂档 = 存储字节


def test_estimate_skips_metadata(tmp_path):
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"w": torch.zeros(10)}, str(p), metadata={"format": "pt"})
    # __metadata__ 不进账：一个 F32 张量 = 40 B
    assert estimate_resident_bytes(p, "int8") == 40


def test_estimate_missing_file_raises_for_caller_to_catch(tmp_path):
    """缺件/坏 header 显式抛（OSError）——调用侧 session._decide_stream_mode 兜成 resident，
    不在估计器里静默吞成 0（0 会让降档判据误判'装得下'）。"""
    import pytest

    with pytest.raises(OSError):
        estimate_resident_bytes(tmp_path / "nope.safetensors", "int8")