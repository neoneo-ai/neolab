"""MOSS 参照运行器 parity 的最小垫片（上游只读源：`reports/spike/upstream/ldm_moss_image_model.py`）。

上游 `MOSSImage` 在 `comfy.model_management.in_training = True` 下走**纯 PyTorch 数学路径**
（不走 `ck.rms_adaln` / `ck.rms_rope_split_half` 融合核），所以只补 ComfyUI 的**管道件**就能真跑：

  · 管道件（数学零贡献，纯转发/空操作）：`model_prefetch` 队列、`patcher_extension` 的
    WrapperExecutor、`utils.repeat_to_batch_size`、`AttentionTensorContainer`、
    `optimized_attention` → `F.scaled_dot_product_attention`；
  · 数学件（**不是**转发，是按 ComfyUI 公开源码逐行重写，用来和引擎对账）：
    `ldm.flux.math.rope`、`ldm.flux.layers.timestep_embedding`、
    `ops.linear_input_act`（`in_training` 分支 = `linear(_eager_input_act(x, "situ"))`，
    `_situ_eager` 见 `reports/spike/upstream/ops.py`：`hidden, gate = x.chunk(2, -1)`）。

本模块**不含任何 `import comfy`**（`tests/test_no_comfy_import.py` 的约束照样成立）：
`comfy.*` 全部是这里现造的 `types.ModuleType`，装进 `sys.modules` 供上游源件 import。
"""
import importlib.util
import math
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "reports" / "spike" / "upstream" / "ldm_moss_image_model.py"


def _mod(name):
    m = types.ModuleType(name)
    m.__path__ = []          # 让它像包一样可被 `import comfy.ldm...` 解析
    return m


def comfy_rope(pos, dim, theta):
    """`comfy.ldm.flux.math.rope` 逐行重写：fp64 频率 + `[[c, -s], [s, c]]` 2x2。"""
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = out.reshape(*out.shape[:-1], 2, 2)
    return out.float()


def comfy_timestep_embedding(t, dim, max_period=10000):
    """`comfy.ldm.flux.layers.timestep_embedding` 逐行重写（无 time_factor：调用方传已放大的 t）。"""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(start=0, end=half, dtype=torch.float32)
                      / half).to(device=t.device)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def situ_eager(x):
    """`comfy.ops._situ_eager` 逐行重写：前 half = hidden、后 half = gate。"""
    hidden, gate = x.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


class AttentionTensorContainer:
    """`comfy.ldm.modules.attention.AttentionTensorContainer` 的最小替身（只做装箱）。"""

    def __init__(self, tensor):
        self.tensor = tensor


def optimized_attention(q, k, v, heads, mask=None, transformer_options=None,
                        preferred_attention=None):
    """`optimized_attention` 的数学替身：`(B, N, heads*hd)` 拆头 -> SDPA -> 摊回。"""
    def raw(t):
        return t.tensor if isinstance(t, AttentionTensorContainer) else t

    q, k, v = raw(q), raw(k), raw(v)
    b, n = q.shape[0], q.shape[1]
    hd = q.shape[-1] // heads
    q = q.view(b, n, heads, hd).transpose(1, 2).contiguous()
    k = k.view(b, n, heads, hd).transpose(1, 2).contiguous()
    v = v.view(b, n, heads, hd).transpose(1, 2).contiguous()
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2).reshape(b, n, heads * hd)


def install_stubs():
    """把 `comfy.*` 脚手架装进 `sys.modules`；返回模块表（便于断言/清理）。"""
    mm = _mod("comfy.model_management")
    mm.in_training = True                    # 上游走训练态纯张量数学
    mm.get_torch_device = lambda *a, **k: torch.device("cpu")

    pf = _mod("comfy.model_prefetch")
    pf.make_prefetch_queue = lambda blocks, device, options=None: None
    pf.prefetch_queue_pop = lambda queue, device, block, dtype=None, malloc_scope=None: None
    pf.malloc_graph_begin = lambda device=None: None
    pf.malloc_graph_end = lambda: None

    patcher = _mod("comfy.patcher_extension")

    class _Executor:
        def __init__(self, fn):
            self.fn = fn

        def execute(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

    class WrapperExecutor:
        @staticmethod
        def new_class_executor(fn, *args, **kwargs):
            return _Executor(fn)

    class WrappersMP:
        DIFFUSION_MODEL = "diffusion_model"

    patcher.WrapperExecutor = WrapperExecutor
    patcher.WrappersMP = WrappersMP
    patcher.get_all_wrappers = lambda kind, options=None: {}

    utils = _mod("comfy.utils")

    def repeat_to_batch_size(tensor, batch):
        if tensor.shape[0] == batch:
            return tensor
        return tensor[:1].expand(batch, *tensor.shape[1:])

    utils.repeat_to_batch_size = repeat_to_batch_size

    ops = _mod("comfy.ops")

    def linear_input_act(linear, x, input_act, act_weight=None, act_eps=0.0,
                         residual=None, residual_scale=None):
        """`in_training` 分支：`linear(act(x))`（`ops.py:linear_input_act` 的 eager 口径）。"""
        if input_act != "situ":
            raise NotImplementedError(f"垫片只转写 situ，收到 {input_act!r}")
        out = linear(situ_eager(x))
        return out if residual is None else torch.addcmul(residual, out, residual_scale)

    def _no_cast(*args, **kwargs):
        raise RuntimeError("训练态不该走 cast_bias_weight（垫片只覆盖纯张量路径）")

    ops.linear_input_act = linear_input_act
    ops.cast_bias_weight = _no_cast
    ops.uncast_bias_weight = lambda *a, **k: None

    quant_ops = _mod("comfy.quant_ops")
    quant_ops.ck = types.SimpleNamespace()

    att = _mod("comfy.ldm.modules.attention")
    att.AttentionTensorContainer = AttentionTensorContainer
    att.optimized_attention = optimized_attention
    att.ComfyAttention = object

    flux_math = _mod("comfy.ldm.flux.math")
    flux_math.rope = comfy_rope
    flux_layers = _mod("comfy.ldm.flux.layers")
    flux_layers.timestep_embedding = comfy_timestep_embedding
    flux = _mod("comfy.ldm.flux")
    flux.math, flux.layers = flux_math, flux_layers
    ldm_mods = _mod("comfy.ldm.modules")
    ldm_mods.attention = att
    ldm = _mod("comfy.ldm")
    ldm.flux, ldm.modules = flux, ldm_mods
    comfy = _mod("comfy")
    comfy.model_management, comfy.model_prefetch = mm, pf
    comfy.patcher_extension, comfy.utils = patcher, utils
    comfy.ops, comfy.quant_ops, comfy.ldm = ops, quant_ops, ldm
    table = {
        "comfy": comfy, "comfy.model_management": mm, "comfy.model_prefetch": pf,
        "comfy.patcher_extension": patcher, "comfy.utils": utils, "comfy.ops": ops,
        "comfy.quant_ops": quant_ops, "comfy.ldm": ldm, "comfy.ldm.flux": flux,
        "comfy.ldm.flux.math": flux_math, "comfy.ldm.flux.layers": flux_layers,
        "comfy.ldm.modules": ldm_mods, "comfy.ldm.modules.attention": att,
    }
    sys.modules.update(table)
    return table


def load_upstream(path=UPSTREAM):
    """按路径加载上游源件（不 import、不入库，只在探针/测试进程里跑）。"""
    install_stubs()
    spec = importlib.util.spec_from_file_location("moss_upstream_ref", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules["moss_upstream_ref"] = module
    spec.loader.exec_module(module)
    return module


def build_reference(module, arch, dtype=torch.float32):
    """按引擎同一份 arch 建上游 `MOSSImage`（`operations` = 引擎自己的 RMSNorm/Linear）。"""
    from neolab.parts.moss import dit as engine_dit

    class Ops:
        Linear = torch.nn.Linear
        RMSNorm = engine_dit.RMSNorm

    return module.MOSSImage(dim=arch["dim"], ffn_dim=arch["ffn_dim"], num_heads=arch["heads"],
                            num_layers=arch["layers"], text_dim=arch["text_dim"],
                            latent_channels=arch["latent_in"], fused_qkv=bool(arch["fused_qkv"]),
                            dtype=dtype, device="cpu", operations=Ops).eval()
