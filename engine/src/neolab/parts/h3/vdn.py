"""VDN-H3 运行时补丁（stage-dmd hybrid attention）—— neolab 实现（R1.2 / 决策 D2/D4/D5）。

参照 = ComfyUI-VDN-H3 插件（Apache-2.0，v1.5.2；vendor 子集 = vdn_h3/branch.py +
vdn_h3/window.py 逐字节，见 engine/vendor/comfyui_vdn_h3/VENDOR.md）。集成层在这里对着
diffusers 骨架重写（插件 hybrid.py 的 PackedLayout/object-patch/comfy 注意力 plumbing 全部
不移植）：骨架原生分离 to_q/to_k/to_v（无 qkv 融合）、norm_q/norm_k RMSNorm、
_apply_rotary_emb、dispatch_attention_fn。adapter 键名本来就是 diffusers 布局（官方
OpenVDN 发布口径），映射 = transformer_blocks 注意力键剥 `.orig` 中缀（官方发布用
HybridAttention 把基座注意力包成 attn.orig；本骨架无包装层），其余直映、无 swiglu 半交换
（r0-survey.md §2.1）。

生命周期（镜像 adapter.py 两阶段纪律；N4 只 merge，bypass 请求在家族校验层显式拒）：

  load_vdn_stage   阶段一：全量校验（零改动）——spec/branch/adapter 键集 + 形状对骨架仲裁
  attach_vdn       阶段二：挂 VDN processor + 逐块惰性 merge 钩子（**零权重改动**）
  publish_layout   家族采样前发布逐请求几何（从 cond 派生 VDNLayout；非连续/锚点几何显式拒）
  release_vdn      逆序卸钩 + 扫描还原 + vendor 缓存清理（会话复用零残留）

惰性 merge（D5，内存账——**按一般用户机器校准，不是开发机口径**）：全量 eager merge
≈ 66GB bf16 + 32GB int8 原件 ≈ 98GB，远超任何一般用户机器（开发机 93.6GB 也容不下），
不可行 → merge 目标权重在块流式 pre-hook 里**逐块逐访问**物化（QT dequantize +
Σ scale·B@A → bf16 影子进 `__dict__["weight"]`），post-hook 还原原引用。绝对账
（v1 配对 = 全量 fl2va int8 基座）：CPU 常驻 = int8 基座 ~32GB（**全量 fl2va 路径的
既有成本，非 VDN 增量**）+ adapter ~1.1GB（BF16 常驻 = 盘上 dtype，访问期 GPU 升
fp32 无损）+ branch 4GB mmap 页缓存（OS 可回收，非 owned）≈ **34GB owned**；GPU 瞬时
~1.3GB/块（bf16 影子，逐访问即放），merge 计算全程 ~2–3 TFLOP。机器档口径：48–64GB
内存舒适；32GB 机器装不下全量 fl2va 基座本身（既有约束，与 VDN 无关）；主流机器路
= pruned 基座配对（19.5GB 基座 + VDN ≈ 22GB owned，32GB 级可跑）——**已实现**：
turbo_pruned_curve_fl2va 逆向转换（direct 部分逐位无损 + adaln 投影 + diff_b 折叠
进 bias），五点证据链与配对集选择见 `_load_pruned_curve` / r0-survey §2.4 修订。
attach 期有 RAM 余量门（`ram_insufficient`）：增量余量不够 = 显式失败，不让系统
OOM-kill；探测失败（非 Windows 且无 /proc）不拦。数值语义 = 插件 merge（解量化 +
bf16 加）；与 ComfyUI 输出的 parity 由 R3.2 门仲裁（若不过 → 排查 ComfyUI 合并后
权重 dtype/GEMM 路径，r0-survey.md §4 D5）。权重从未被持久改动 → release 是构造性
零残留（比快照还原更强）。

merge 机制细节（与 dit.py:attach_qt_streaming 的类型守卫咬合）：
  - QT 目标（int8 基座块权重）：qt 流式 pre 先把 QT 搬上卡（`__dict__["weight"]`）；
    VDN pre 在其后 dequantize + 加 delta → bf16 影子替换 `__dict__["weight"]`；
    VDN post 还原 attach 期捕获的 **CPU QT 引用**（不还原卡上副本——否则跨访问驻留
    ~32GB）；qt post 的守卫见影子非 QT → 跳过，链自洽。
  - Parameter 目标（token_refiner 的 bf16 权重等）：VDN pre 物化影子进 `__dict__`
    （实例字典优先于 _parameters 解析），post pop 影子即回原 Parameter（原件从未动，
    零值快照）。`mod.to()` 不动 `__dict__` 条目 → 无 D2H 往返。
  - 中断防御：forward 抛异常时 post 钩子不跑 → release 的扫描对全部目标无条件还原
    （幂等），块设备状态由下一发请求的流式钩子自愈 + unload_dit 兜底。

窗口 softmax 只走精确 SDPA（插件纪律：量化/优化 override 会软化输出——released 模型
在精确局部注意力上验收）；full-cover 回退 = 骨架 base 语义（dispatch_attention_fn +
ambient attention_backend 上下文，与 MiniMaxH3AttnProcessor 逐位同参）。fast_kernels /
flex 后端不移植（N2）：vendor 死代码永不启用，请求侧显式拒（R2 家族校验）。
"""
import json
import logging
import re
from pathlib import Path

import torch

from neolab.errors import EngineError

_log = logging.getLogger("neolab.vdn")

# ---- 校验面常量（插件 spec.py SUPPORTED 集合移植，D8）----
SUPPORTED_DELTA_RULES = ("vdn_solve", "sana_scaled", "vdn_scaled")
SUPPORTED_ANCHORS = ("none", "columns", "rows", "both")
SUPPORTED_BRIDGES = ("alpha", "none")
SHORT_CONV_TARGETS = ("q", "k", "v")
BRANCH_FILE = "model.safetensors"
BRANCH_FILE_INT8 = "model_int8_convrot_comfyui.safetensors"
REQUIRED_ADAPTERS = ("default", "turbo")   # v1 = 8 步契约（default+turbo 同 merge）；stage-b 50 步 = R4
# pruned 兼容转换件（schema t8.openvdn_h3.pruned_curve_adapter.v1）：pruned 骨架配对专用
# （用户机器内存档 ~22GB owned 的主流路，r0-survey §2.4 修订 / D9）。无 adapter_config
# （manifest 驱动）；569 键 = 208 个 direct ComfyUI 融合模块（= 312 个 diffusers 投影，
# 逆向逐位无损）+ 51 条投影 adaln（A 入维 = 查表秩）+ 51 条 diff_b（bias 修正）。
CURVE_ADAPTER_DIR = "turbo_pruned_curve_fl2va"
CURVE_SCHEMA = "t8.openvdn_h3.pruned_curve_adapter.v1"

# 分支张量必需键（插件 spec.load_vdn_checkpoint 的 missing 集合 + gate/conv 按 cfg 扩）
_BRANCH_BASE_KEYS = frozenset({
    "to_out_linear.weight", "beta_proj.weight", "norm.weight",
    "alpha.A_log", "alpha.dt_bias", "alpha.down.weight", "alpha.up.weight",
    "output_gate.down.weight", "output_gate.up.weight", "output_gate.up.bias"})

# adapter peft 键：`<模块路径>.lora_<A|B>.<adapter名>.weight`（名内嵌是官方发布口径，
# 区别于 pi-H3 的 `.lora_A.weight`——两种形态都按 `.lora_` 切分后取 side，r0-survey §2.1）
_ADAPTER_KEY_RE = re.compile(r"^(?P<mod>.+)\.lora_(?P<side>[AB])\.(?P<name>[^.]+)\.weight$")

_LAYOUT_LOG_SEEN = set()


def _invalid(msg, **details):
    raise EngineError("vdn_checkpoint_invalid", msg, details=details)


# VDN 增量内存余量门：adapter 常驻另计，这里覆盖 OS 抖动/页缓存余量（一般用户机器
# 口径——基座 ~32GB 是装载期已付的既有成本，VDN 净增量只有 adapter + 访问期瞬时）。
_VDN_RAM_MARGIN_MB = 2048


def _ram_headroom_mb():
    """可用物理内存（MB）；探测失败返回 None = 不拦（conftest 门禁同纪律：探不到
    就不拿探测本身当拒绝理由）。Windows 走 GlobalMemoryStatusEx，其余走 /proc/meminfo。"""
    try:
        import ctypes

        class _MSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        stat = _MSEX()
        stat.dwLength = ctypes.sizeof(_MSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullAvailPhys // (1024 * 1024))
    except (OSError, AttributeError):
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _current_weight(module):
    """模块当前权重：QuantizedTensor 挂 `__dict__`，Parameter 挂 `_parameters`
    （与 adapter.py:_current_weight 同口径；独立小件不复用私有名）。"""
    weight = module.__dict__.get("weight")
    if weight is None:
        weight = module._parameters.get("weight")
    return weight


# ---------------------------------------------------------------- branch 装载 --

_HANDLES = {}


def _handle(path, device):
    """每 (文件, 设备) 一个 mmap 句柄：OS 页缓存管驻留，分支权重按需直读上卡，
    从不 accumulate 成 owned CPU 张量（插件 --fast-disk 同哲学）。"""
    h = _HANDLES.get((path, device))
    if h is None:
        from safetensors import safe_open
        h = safe_open(path, framework="pt", device=device)
        _HANDLES[(path, device)] = h
    return h


class LazyBranchTensor:
    """盘上分支权重描述子：resolve() 时从 safetensors mmap 直读到目标设备/dtype。
    （插件 spec.LazyBranchTensor 的 plain 路径移植；int8/comfy_quant conf 路径 = R4，
    装载期显式拒——盘上 stage-dmd 只有 bf16 件。）"""

    __slots__ = ("_path", "_key", "shape", "dtype")

    def __init__(self, path, key, shape, dtype):
        self._path = path
        self._key = key
        self.shape = shape
        self.dtype = dtype

    def resolve(self, device, dtype=None):
        h = _handle(self._path, str(device))
        t = h.get_tensor(self._key)
        return t if dtype is None or t.dtype == dtype else t.to(dtype)


def _lazy_branch_sd(path):
    """分支文件全张量描述子（header 级，零载权重）。comfy_quant 键 = int8 变体 → 显式拒。"""
    from neolab.quant.dequant import DTYPES
    from neolab.quant.header import read_header

    header = read_header(str(path))
    conf_keys = [k for k in header if k.endswith(".comfy_quant")]
    if conf_keys:
        _invalid(f"分支文件带 {len(conf_keys)} 条 comfy_quant 量化键——int8 branch 变体 "
                 f"v1 不验收（R4 选项），请用 plain bf16 {BRANCH_FILE}",
                 file=str(path), conf_keys=conf_keys[:6])
    scale_keys = [k for k in header if k.endswith(".weight_scale")]
    if scale_keys:
        _invalid(f"分支文件带 {len(scale_keys)} 条 weight_scale 键——量化变体 v1 不验收",
                 file=str(path))
    out = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dt = DTYPES.get(meta["dtype"])
        if dt is None:
            _invalid(f"分支文件未知 dtype {meta['dtype']!r}（键 {key}）", file=str(path), key=key)
        out[key] = LazyBranchTensor(str(path), key, torch.Size(meta["shape"]), dt)
    return out


def _transform_config(spec, stage_dir):
    """model_spec 的 hybrid_attention transform 校验（插件 transform_config 移植，
    ValueError 面换 EngineError）；返回处理器/LinearBranch 消费的 cfg dict。"""
    transforms = [t for t in spec.get("transforms", []) if t.get("type") == "hybrid_attention"]
    if len(transforms) != 1:
        _invalid(f"model_spec.json 必须恰有一条 hybrid_attention transform，实得 {len(transforms)} 条",
                 stage=str(stage_dir))
    t = transforms[0]
    if t.get("version") != 2:
        _invalid(f"hybrid_attention transform 版本 {t.get('version')!r}；本引擎读 version 2"
                 f"（released VDN-H3 格式）", stage=str(stage_dir))
    cfg = t["config"]
    lin, soft = cfg["linear_attention"], cfg["softmax_attention"]
    if lin["delta_rule"] not in SUPPORTED_DELTA_RULES:
        _invalid(f"delta_rule {lin['delta_rule']!r} 不受支持（{SUPPORTED_DELTA_RULES}）",
                 stage=str(stage_dir))
    if lin["bridge"] not in SUPPORTED_BRIDGES:
        _invalid(f"bridge {lin['bridge']!r} 不受支持（{SUPPORTED_BRIDGES}）", stage=str(stage_dir))
    targets = lin.get("short_conv", {}).get("targets", [])
    if any(x not in SHORT_CONV_TARGETS for x in targets):
        _invalid(f"short_conv targets {targets} 不受支持（{SHORT_CONV_TARGETS}）",
                 stage=str(stage_dir))
    if cfg.get("anchor_frames") not in SUPPORTED_ANCHORS:
        _invalid(f"anchor_frames {cfg.get('anchor_frames')!r} 不受支持（{SUPPORTED_ANCHORS}）",
                 stage=str(stage_dir))
    if not isinstance(soft["radius"], int) or not isinstance(lin["linear_head_dim"], int):
        _invalid("radius 与 linear_head_dim 必须是已解出的 int", stage=str(stage_dir))
    return dict(
        enable_softmax_gate=bool(cfg.get("enable_softmax_gate", True)),
        anchor_frames=cfg["anchor_frames"],
        radius=int(soft["radius"]),
        chunk=int(soft.get("chunk", 0)),
        delta_rule=lin["delta_rule"],
        bridge=lin["bridge"],
        a_fp32=bool(lin.get("a_fp32", True)),
        linear_head_dim=int(lin["linear_head_dim"]),
        short_conv=tuple(targets),
        enable_text_state=bool(lin.get("enable_text_state", False)),
    )


def expected_branch_shapes(hidden, heads, head_dim, lin_dim, short_conv):
    """每块分支张量期望形状表（插件 nodes.py:119-130 移植，D8）。"""
    exp = {
        "to_out_linear.weight": (hidden, heads * lin_dim),
        "beta_proj.weight": (heads, hidden),
        "alpha.A_log": (heads,),
        "alpha.dt_bias": (heads * lin_dim,),
        "alpha.down.weight": (lin_dim, hidden),
        "alpha.up.weight": (heads * lin_dim, lin_dim),
        "output_gate.down.weight": (lin_dim, hidden),
        "output_gate.up.weight": (heads * lin_dim, lin_dim),
        "output_gate.up.bias": (heads * lin_dim,),
        "softmax_gate.up.weight": (heads, hidden),
        "softmax_gate.up.bias": (heads,),
        "norm.weight": (lin_dim,),
    }
    channels = heads * head_dim
    for t in short_conv:
        exp[f"short_conv.{t}_sp.weight"] = (channels, 1, 5, 5)
        exp[f"short_conv.{t}_tm.weight"] = (channels, 1, 5)
    return exp


def _expected_branch_keys(cfg):
    keys = set(_BRANCH_BASE_KEYS)
    if cfg["enable_softmax_gate"]:
        keys |= {"softmax_gate.up.weight", "softmax_gate.up.bias"}
    for t in cfg["short_conv"]:
        keys |= {f"short_conv.{t}_sp.weight", f"short_conv.{t}_tm.weight"}
    return keys


# ---------------------------------------------------------------- adapter 面 --

def skeleton_module_path(adapter_mod):
    """adapter 模块路径 → 骨架模块路径：transformer_blocks 注意力剥 `.orig` 中缀
    （官方发布的 HybridAttention 包装名）；其余直映（refiner/adaln/ff/norm_out 本就
    diffusers 原生名，r0-survey §2.1）。"""
    return adapter_mod.replace(".attn.orig.", ".attn.")


def expand_adapter_targets(targets, num_blocks, n_refiner):
    """adapter 配置的 targets（通配/裸后缀/全路径三形态）→ 期望模块路径集（adapter 路径空间）。"""
    mods = set()
    for t in targets:
        if t.startswith("token_refiner.refiner_blocks.*."):
            suffix = t[len("token_refiner.refiner_blocks.*."):]
            for n in range(n_refiner):
                mods.add(f"token_refiner.refiner_blocks.{n}.{suffix}")
        elif t.startswith("attn."):
            for n in range(num_blocks):
                mods.add(f"transformer_blocks.{n}.{t}")
        else:
            mods.add(t)
    return mods


def _per_module_scale(adapter_cfg, module):
    """peft alpha/rank 逐模块尺度（插件 adapters.per_module_scale 原样移植；
    rank_pattern/alpha_pattern 子串匹配）。"""
    cfg = adapter_cfg.get("config", adapter_cfg)
    rank = cfg.get("rank", 64)
    alpha = cfg.get("alpha", rank)
    for pattern, value in (cfg.get("rank_pattern") or {}).items():
        if pattern in module:
            rank = value
    for pattern, value in (cfg.get("alpha_pattern") or {}).items():
        if pattern in module:
            alpha = value
    return alpha / rank


def _module_rank(adapter_cfg, module):
    cfg = adapter_cfg.get("config", adapter_cfg)
    rank = cfg.get("rank", 64)
    for pattern, value in (cfg.get("rank_pattern") or {}).items():
        if pattern in module:
            rank = value
    return int(rank)


def _parse_adapter_keys(keys, name):
    """safetensors 键集 → {adapter 模块路径: {"A": 键, "B": 键}}；peft 后缀内嵌的
    adapter 名必须全文件一致且 == 目录名（形态漂移显式拒）。"""
    out = {}
    infix_seen = set()
    for key in keys:
        m = _ADAPTER_KEY_RE.match(key)
        if m is None:
            _invalid(f"adapter {name} 有非 LoRA 形态键：{key!r}——键集必须纯 A/B 对",
                     adapter=name, key=key)
        if m.group("name") != name:
            _invalid(f"adapter {name} 的键内嵌名 {m.group('name')!r} 与目录名不符",
                     adapter=name, key=key)
        infix_seen.add(m.group("side"))
        entry = out.setdefault(m.group("mod"), {})
        side = m.group("side")
        if side in entry:
            _invalid(f"adapter {name} 键重复：{key!r}", adapter=name, key=key)
        entry[side] = key
    for mod, sides in out.items():
        if set(sides) != {"A", "B"}:
            missing_side = next(s for s in ("A", "B") if s not in sides)
            _invalid(f"adapter {name} 模块 {mod} 缺 lora_{missing_side} "
                     f"——半截 LoRA 对，显式拒", adapter=name, module=mod, sides=sorted(sides))
    return out


# ------------------------------------------------- pruned curve 件（逆向转换）--

def reverse_qkv_fold(a, b):
    """ComfyUI 融合 qkv LoRA 对 → (to_q, to_k, to_v) 三对 diffusers 投影。

    转换方向（插件 adapters.convert_adapter）：A_fused = vstack(A_i)（3r, in），
    B_fused 块对角（B_i 落在 [i·out:(i+1)·out, i·r:(i+1)·r]，其余为 0）。逆向 =
    按块取切片，**逐位无损**（纯行列切片、无数值运算）——真件 turbo_pruned_curve_fl2va
    的 direct 部分对标准 turbo 逐值一致（err=0）已实证（test_h3_vdn_pruned）。
    调用方必须用 `_curve_block_entries` 的块对角重建校验兜住「非块对角 = 静默丢失」。
    """
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"qkv LoRA 对必须 2-D：A {tuple(a.shape)} / B {tuple(b.shape)}")
    if a.shape[0] % 3 or b.shape[0] % 3 or b.shape[1] != a.shape[0]:
        raise ValueError(f"qkv 融合形状不自洽：A {tuple(a.shape)} / B {tuple(b.shape)}")
    r = a.shape[0] // 3
    out3 = b.shape[0] // 3
    return [(a[i * r:(i + 1) * r].clone(),
             b[i * out3:(i + 1) * out3, i * r:(i + 1) * r].clone())
            for i in range(3)]


def undo_swiglu_swap(b):
    """ComfyUI fc1 [gate; value] → diffusers [value; gate]：半行交换是对合运算
    （插件 convert_adapter 正向同一交换），逐位无损。"""
    if b.ndim != 2 or b.shape[0] % 2:
        raise ValueError(f"swiglu 融合行数非法：{tuple(b.shape)}")
    half = b.shape[0] // 2
    return torch.cat([b[half:], b[:half]], dim=0)


def skeleton_is_pruned(model):
    """内存骨架的 pruned 判定（is_pruned_header 的内存版）：time_embedder 带查表
    buffer 且 adaln 入维 == 表秩。返回 (pruned, table|None)。"""
    table = None
    te = getattr(model, "time_embedder", None)
    if te is not None and hasattr(te, "_buffers"):
        table = te._buffers.get("table")
    if table is None:
        return False, None
    adaln_in = int(_current_weight(model.transformer_blocks[0].adaln_proj.linear).shape[1])
    return adaln_in == int(table.shape[1]), table


def _table_sha256(table):
    """查表 fp32 C 序字节 sha256（manifest `adaln_t_table.raw_sha256` 同口径——
    已对真件实证：文件原始字节 == fp32 C 序 == ac8727…）。"""
    import hashlib
    return hashlib.sha256(
        table.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def expected_curve_keys(num_blocks, n_refiner):
    """curve 件期望键集（569 = 块 (8+3)×N + refiner 8×R + final_layer 3）。"""
    keys = set()
    for n in range(num_blocks):
        p = f"diffusion_model.blocks.{n}"
        for sub in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            keys |= {f"{p}.{sub}.lora_A.weight", f"{p}.{sub}.lora_B.weight"}
        keys |= {f"{p}.adaln_proj.linear.lora_A.weight",
                 f"{p}.adaln_proj.linear.lora_B.weight",
                 f"{p}.adaln_proj.linear.diff_b"}
    for n in range(n_refiner):
        p = f"diffusion_model.token_refiner.blocks.{n}"
        for sub in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            keys |= {f"{p}.{sub}.lora_A.weight", f"{p}.{sub}.lora_B.weight"}
    p = "diffusion_model.final_layer"
    keys |= {f"{p}.adaln_proj.linear.lora_A.weight",
             f"{p}.adaln_proj.linear.lora_B.weight",
             f"{p}.adaln_proj.linear.diff_b"}
    return keys


def _curve_shape_gate(what, got, want, stage_dir, key):
    if tuple(got) != tuple(want):
        _invalid(f"pruned_curve {what} 形状 {tuple(got)} != 骨架期望 {tuple(want)}"
                 f"（键 {key}）——基座与转换件不配对，显式拒",
                 stage=str(stage_dir), key=key, got=list(got), want=list(want))


def _load_pruned_curve(adir, model, num_blocks, n_refiner, stage_dir, table):
    """turbo_pruned_curve_fl2va（ComfyUI 融合格式、manifest 驱动）→ merge 计划。

    五点证据链（r0-survey §2.4 修订）：
      1. 基座同源：manifest `inputs.pruned_model.sha256` == 出厂 pruned 件；
      2. 投影空间锚定：manifest `adaln_t_table.raw_sha256` == 骨架查表原始字节
         （本函数实验——错表 = 错投影坐标，显式拒）；
      3. direct 部分（208 融合模块 = 312 投影）逆向**逐位无损**：qkv 块对角三分
         （带块对角重建校验，非块对角 = 静默丢失 → 拒）、fc1 半交换逆、out_proj/fc2
         直取、refiner 改根、`diffusion_model.blocks.N` → `transformer_blocks.N`；
      4. 投影 adaln：A (r, 表秩) 恰合 pruned `Linear(rank, ·)` 入维，B (out, r)；
      5. diff_b：pruned linear `bias=True` 且 forward 直通 linear 输出（无 silu）
         → `bias += diff_b` 等价输出加，走权重域（bias 影子复用 weight 影子机制）。
    scale 全 1.0（转换件无 config；turbo 原 scale 即 1.0，逆向无损已证）。
    常驻策略：load 期完成逆向（阶段一仍零模型改动），plan 条目持 bf16 张量
    （`resident: True`），attach 期不再读文件。
    """
    from safetensors import safe_open

    manifest_file = adir / "adapter_model.safetensors.manifest.json"
    weights_file = adir / "adapter_model.safetensors"
    if not manifest_file.is_file() or not weights_file.is_file():
        _invalid(f"pruned_curve 件缺 adapter_model.safetensors[.manifest.json]",
                 stage=str(stage_dir), adapter=CURVE_ADAPTER_DIR)
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        _invalid(f"pruned_curve manifest 解析失败：{exc}", stage=str(stage_dir))
    if manifest.get("schema") != CURVE_SCHEMA:
        _invalid(f"pruned_curve manifest schema={manifest.get('schema')!r} ≠ "
                 f"{CURVE_SCHEMA!r}——未验收形态，显式拒", stage=str(stage_dir))
    if table is None:
        _invalid("pruned_curve 件要求 pruned 骨架（adaln_t_table 查表）——标准骨架"
                 "adaln 入维不合，显式拒", stage=str(stage_dir))
    want_sha = (manifest.get("adaln_t_table") or {}).get("raw_sha256")
    got_sha = _table_sha256(table)
    if want_sha != got_sha:
        _invalid(f"pruned_curve 投影空间未锚定本骨架查表：manifest raw_sha256="
                 f"{want_sha} ≠ 骨架表 {got_sha}——错表 = 错投影坐标，显式拒",
                 stage=str(stage_dir), manifest=want_sha, skeleton=got_sha)

    with safe_open(str(weights_file), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        expected = expected_curve_keys(num_blocks, n_refiner)
        missing = sorted(expected - set(keys))
        extra = sorted(set(keys) - expected)
        if missing or extra:
            _invalid(f"pruned_curve 键集与期望形态不符（期望 {len(expected)} 键）："
                     f"缺 {len(missing)}（前 3：{missing[:3]}）、多 {len(extra)}"
                     f"（前 3：{extra[:3]}）——半截件与形态外内容都显式拒",
                     stage=str(stage_dir), missing=missing[:12], extra=extra[:12])
        plan = []
        for n in range(num_blocks):
            plan += _curve_block_entries(f, model, f"diffusion_model.blocks.{n}",
                                         f"transformer_blocks.{n}", stage_dir, adaln=True)
        for n in range(n_refiner):
            plan += _curve_block_entries(f, model, f"diffusion_model.token_refiner.blocks.{n}",
                                         f"token_refiner.refiner_blocks.{n}", stage_dir,
                                         adaln=False)
        plan += _curve_normout_entries(f, model, stage_dir)
    return {"path": str(weights_file), "cfg": manifest, "plan": plan, "resident": True}


def _curve_block_entries(f, model, cpre, spath, stage_dir, *, adaln):
    """单块（或 refiner 块）的 curve 件逆向：qkv 三分 / out_proj / fc1 交换逆 /
    fc2（+ adaln 投影 + diff_b，仅 transformer 块）。形状全部对骨架实读仲裁。"""
    out = []
    # --- attn qkv：融合对 → 三分（块对角重建校验兜「静默丢失」）---
    a_q = f.get_tensor(f"{cpre}.attn.qkv_proj.lora_A.weight")
    b_q = f.get_tensor(f"{cpre}.attn.qkv_proj.lora_B.weight")
    to_q = model.get_submodule(f"{spath}.attn.to_q")
    hidden_f = int(_current_weight(to_q).shape[1])
    inner_f = int(_current_weight(to_q).shape[0])
    _curve_shape_gate("qkv.lora_A 列维", (a_q.shape[1],), (hidden_f,), stage_dir,
                      f"{cpre}.attn.qkv_proj.lora_A.weight")
    try:
        pairs = reverse_qkv_fold(a_q, b_q)      # 形状不自洽 = ValueError → 显式拒
    except ValueError as exc:
        _invalid(f"pruned_curve {cpre} qkv 融合形状不自洽：{exc}",
                 stage=str(stage_dir), key=f"{cpre}.attn.qkv_proj")
    r = a_q.shape[0] // 3
    _curve_shape_gate("qkv.lora_B", (b_q.shape[0], b_q.shape[1]),
                      (3 * inner_f, 3 * r), stage_dir, f"{cpre}.attn.qkv_proj.lora_B.weight")
    recon = torch.zeros_like(b_q)
    for i, (_, bi) in enumerate(pairs):
        out3 = inner_f
        recon[i * out3:(i + 1) * out3, i * r:(i + 1) * r] = bi
    if not torch.equal(recon, b_q):
        _invalid(f"pruned_curve {cpre} qkv.lora_B 非块对角——逆向会静默丢失内容，显式拒",
                 stage=str(stage_dir), key=f"{cpre}.attn.qkv_proj.lora_B.weight")
    for proj, (pa, pb) in zip(("to_q", "to_k", "to_v"), pairs):
        out.append({"module": f"{spath}.attn.{proj}", "a": pa, "b": pb,
                    "scale": 1.0, "rank": int(r)})
    # --- attn out_proj → to_out.0 ---
    a_o = f.get_tensor(f"{cpre}.attn.out_proj.lora_A.weight")
    b_o = f.get_tensor(f"{cpre}.attn.out_proj.lora_B.weight")
    to_out = model.get_submodule(f"{spath}.attn.to_out.0")
    of, inf = tuple(_current_weight(to_out).shape)
    rank_o = int(a_o.shape[0])
    _curve_shape_gate("out_proj.lora_A", a_o.shape, (rank_o, inner_f), stage_dir,
                      f"{cpre}.attn.out_proj.lora_A.weight")
    _curve_shape_gate("out_proj.lora_B", b_o.shape, (of, rank_o), stage_dir,
                      f"{cpre}.attn.out_proj.lora_B.weight")
    out.append({"module": f"{spath}.attn.to_out.0", "a": a_o, "b": b_o,
                "scale": 1.0, "rank": rank_o})
    # --- mlp fc1（半交换逆）/ fc2 ---
    a_1 = f.get_tensor(f"{cpre}.mlp.fc1.lora_A.weight")
    b_1 = f.get_tensor(f"{cpre}.mlp.fc1.lora_B.weight")
    proj_mod = model.get_submodule(f"{spath}.ff.net.0.proj")
    pf, pi_ = tuple(_current_weight(proj_mod).shape)
    rank_1 = int(a_1.shape[0])
    _curve_shape_gate("fc1.lora_A", a_1.shape, (rank_1, hidden_f), stage_dir,
                      f"{cpre}.mlp.fc1.lora_A.weight")
    _curve_shape_gate("fc1.lora_B", b_1.shape, (pf, rank_1), stage_dir,
                      f"{cpre}.mlp.fc1.lora_B.weight")
    out.append({"module": f"{spath}.ff.net.0.proj", "a": a_1,
                "b": undo_swiglu_swap(b_1), "scale": 1.0, "rank": rank_1})
    a_2 = f.get_tensor(f"{cpre}.mlp.fc2.lora_A.weight")
    b_2 = f.get_tensor(f"{cpre}.mlp.fc2.lora_B.weight")
    fc2 = model.get_submodule(f"{spath}.ff.net.2")
    f2o, f2i = tuple(_current_weight(fc2).shape)
    rank_2 = int(a_2.shape[0])
    _curve_shape_gate("fc2.lora_A", a_2.shape, (rank_2, f2i), stage_dir,
                      f"{cpre}.mlp.fc2.lora_A.weight")
    _curve_shape_gate("fc2.lora_B", b_2.shape, (f2o, rank_2), stage_dir,
                      f"{cpre}.mlp.fc2.lora_B.weight")
    out.append({"module": f"{spath}.ff.net.2", "a": a_2, "b": b_2,
                "scale": 1.0, "rank": rank_2})
    # --- adaln（投影件 + diff_b）：仅 transformer 块 ---
    if adaln:
        out += _curve_adaln_entry(f, model, f"{cpre}.adaln_proj.linear",
                                  f"{spath}.adaln_proj.linear", stage_dir)
    return out


def _curve_adaln_entry(f, model, cpre, spath, stage_dir):
    """投影 adaln LoRA + diff_b → bias_delta（pruned linear bias=True、forward 直通
    linear 输出 → bias 折叠 ≡ 输出加，r0-survey §2.4 修订第 5 点）。"""
    a = f.get_tensor(f"{cpre}.lora_A.weight")
    b = f.get_tensor(f"{cpre}.lora_B.weight")
    db = f.get_tensor(f"{cpre}.diff_b")
    linear = model.get_submodule(spath)
    wf, wif = tuple(_current_weight(linear).shape)
    rank = int(a.shape[0])
    _curve_shape_gate("adaln.lora_A", a.shape, (rank, wif), stage_dir,
                      f"{cpre}.lora_A.weight")
    _curve_shape_gate("adaln.lora_B", b.shape, (wf, rank), stage_dir,
                      f"{cpre}.lora_B.weight")
    _curve_shape_gate("adaln.diff_b", db.shape, (wf,), stage_dir, f"{cpre}.diff_b")
    bias = linear._parameters.get("bias")
    if bias is None:
        _invalid(f"pruned_curve {spath}：diff_b 需要目标带 bias，骨架没有——显式拒",
                 stage=str(stage_dir), module=spath)
    return [{"module": spath, "a": a, "b": b, "scale": 1.0, "rank": rank,
             "bias_delta": db}]


def _curve_normout_entries(f, model, stage_dir):
    """final_layer.adaln_proj.linear → norm_out.linear（投影 adaln + diff_b）。"""
    return _curve_adaln_entry(f, model, "diffusion_model.final_layer.adaln_proj.linear",
                              "norm_out.linear", stage_dir)


def load_vdn_stage(stage_dir, model):
    """阶段一：VDN stage 全量校验（**零改动**——只读 spec/branch/adapter 的 header 与
    骨架形状）。返回 stage 描述子（attach_vdn 消费）；任何不符 = EngineError
    (`vdn_checkpoint_invalid`)，不静默降级。

    校验面（D8）：format_version==2；base 指向 diffusers MiniMaxH3Transformer3DModel；
    hybrid_attention v2 transform 字段（SUPPORTED 集合）；分支文件键集/形状 vs
    期望表（骨架 heads/head_dim/hidden + cfg lin_dim 派生）；块数 vs 骨架；
    adapter 配对集按**骨架事实**选（pruned 判定 = time_embedder 查表 buffer + adaln
    入维 == 表秩，`skeleton_is_pruned`）：
      - 标准骨架 → default + turbo（键集 vs targets 展开、A(r,in)/B(out,r) 仲裁）；
      - pruned 骨架 → default + turbo_pruned_curve_fl2va（curve 件加载与五点证据链
        见 `_load_pruned_curve`；标准 turbo 对 pruned 骨架的 adaln 入维不合，形状
        仲裁本来也会拒——配对集选择让它死在明处）。

    adapters/ 下与配对集不符的目录不消费（标准骨架上的 curve 件 = pruned 专用，
    忽略并落日志；反之缺必需件 = 显式拒）。
    """
    from safetensors import safe_open

    stage_dir = Path(str(stage_dir))
    if not stage_dir.is_dir():
        _invalid(f"VDN stage 目录不存在：{stage_dir}", stage=str(stage_dir))
    spec_path = stage_dir / "model_spec.json"
    if not spec_path.is_file():
        _invalid(f"{stage_dir} 缺 model_spec.json——保持官方发布目录结构完整"
                 f"（huggingface.co/OpenVDN/vdn-minimax-h3 的 stage-… 目录原样）",
                 stage=str(stage_dir))
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        _invalid(f"model_spec.json 解析失败：{exc}", stage=str(stage_dir))
    if spec.get("format_version") != 2:
        _invalid(f"model_spec format_version={spec.get('format_version')!r} ≠ 2"
                 f"（released VDN-H3 格式）", stage=str(stage_dir), version=spec.get("format_version"))
    base = spec.get("base") or {}
    if base.get("class_name") != "MiniMaxH3Transformer3DModel" or base.get("library") != "diffusers":
        _invalid(f"model_spec.base 不指向 diffusers MiniMaxH3Transformer3DModel："
                 f"{base.get('library')!r}/{base.get('class_name')!r}——本补丁只对 diffusers 骨架",
                 stage=str(stage_dir), base=base)
    cfg = _transform_config(spec, stage_dir)

    # ---- 骨架几何 ----
    blocks = list(model.transformer_blocks)
    num_blocks = len(blocks)
    n_refiner = len(model.token_refiner.refiner_blocks)
    attn0 = blocks[0].attn
    heads, head_dim = int(attn0.heads), int(attn0.head_dim)
    hidden = int(attn0.to_q.in_features)
    lin_dim = int(cfg["linear_head_dim"])
    if heads * lin_dim != int(attn0.inner_dim):
        _invalid(f"分支几何 heads·lin_dim={heads}×{lin_dim}={heads * lin_dim} ≠ 骨架 "
                 f"inner_dim={attn0.inner_dim}——checkpoint 与骨架不配对",
                 stage=str(stage_dir), heads=heads, lin_dim=lin_dim,
                 inner_dim=int(attn0.inner_dim))
    if getattr(attn0, "fused_projections", False):
        _invalid("骨架是 fused-projections 变体（to_qkv）——VDN adapter 键是分离 "
                 "to_q/to_k/to_v，不配对，显式拒", stage=str(stage_dir))

    # ---- 分支文件 ----
    branch_path = stage_dir / "linear_branch" / BRANCH_FILE
    if not branch_path.is_file():
        int8_path = stage_dir / "linear_branch" / BRANCH_FILE_INT8
        if int8_path.is_file():
            _invalid("stage 只有 int8 branch 变体——v1 不验收（R4 选项），"
                     "需要 plain bf16 model.safetensors", stage=str(stage_dir))
        _invalid(f"缺 linear_branch/{BRANCH_FILE}", stage=str(stage_dir))
    descriptors = _lazy_branch_sd(branch_path)

    # 块分组（插件 _group_branch_tensors 口径：前缀剥 + `linear_attention.` 剥）
    prefix = "transformer_blocks."
    branch_max = -1
    for key in descriptors:
        if not key.startswith(prefix) or ".attn.to_out_linear.weight" not in key:
            continue
        idx = key[len(prefix):].split(".", 1)[0]
        if idx.isdigit():
            branch_max = max(branch_max, int(idx))
    num_branch_blocks = branch_max + 1
    if num_branch_blocks != num_blocks:
        _invalid(f"checkpoint 有 {num_branch_blocks} 块但装载的骨架有 {num_blocks} 块——"
                 f"VDN checkpoint 与基座模型不配对", stage=str(stage_dir),
                 branch_blocks=num_branch_blocks, model_blocks=num_blocks)

    expected_shapes = expected_branch_shapes(hidden, heads, head_dim, lin_dim, cfg["short_conv"])
    expected_keys = _expected_branch_keys(cfg)
    branches = []
    attn_prefix = ".attn."
    for i in range(num_blocks):
        head = f"{prefix}{i}{attn_prefix}"
        w = {}
        for key, tensor in descriptors.items():
            if not key.startswith(head):
                continue
            name = key[len(head):]
            if name.startswith("linear_attention."):
                name = name[len("linear_attention."):]
            if name not in expected_keys:
                _invalid(f"块 {i} 有未登记的分支张量 {key!r}——形态外内容，显式拒",
                         stage=str(stage_dir), block=i, key=key)
            want = expected_shapes.get(name)
            if want is not None and tuple(tensor.shape) != want:
                _invalid(f"块 {i} 分支张量 {name} 形状 {tuple(tensor.shape)} != 期望 {want}"
                         f"（hidden={hidden} heads={heads} head_dim={head_dim} "
                         f"lin_dim={lin_dim} 派生）——checkpoint 与骨架不配对",
                         stage=str(stage_dir), block=i, key=name,
                         got=list(tensor.shape), want=list(want))
            w[name] = tensor
        missing = sorted(expected_keys - set(w))
        if missing:
            _invalid(f"块 {i} 缺分支张量：{missing}——半截分支，显式拒",
                     stage=str(stage_dir), block=i, missing=missing)
        branches.append(w)
    stray = [k for k in descriptors if not k.startswith(prefix)]
    if stray:
        _invalid(f"分支文件有块外键 {len(stray)} 条（前 3：{stray[:3]}）——形态外内容，显式拒",
                 stage=str(stage_dir))

    # ---- adapters：配对集按骨架事实选（pruned → default+curve；标准 → default+turbo）----
    pruned, table = skeleton_is_pruned(model)
    adapters_root = stage_dir / "adapters"
    adapters = {}
    if pruned:
        required = ("default", CURVE_ADAPTER_DIR)
    else:
        required = REQUIRED_ADAPTERS
        if (adapters_root / CURVE_ADAPTER_DIR).is_dir():
            _log.info("[vdn] 标准骨架：%s 不消费（pruned 专用转换件）", CURVE_ADAPTER_DIR)
    for name in required:
        adir = adapters_root / name
        if not adir.is_dir():
            if name == CURVE_ADAPTER_DIR:
                _invalid(f"pruned 骨架配对需要 adapters/{CURVE_ADAPTER_DIR}/——标准 "
                         f"turbo 的 adaln 入维 2688 与 pruned rank-{int(table.shape[1])} "
                         f"不合（r0-survey §2.4）；该件是 turbo 的 pruned 兼容转换"
                         f"（direct 部分逐位无损 + adaln 投影 + diff_b 修正）",
                         stage=str(stage_dir), adapter=name)
            _invalid(f"stage 缺必需 adapter 目录 adapters/{name}/——8 步契约需要 "
                     f"default+配对 turbo 件同 merge（stage-b 50 步路线 = R4）",
                     stage=str(stage_dir), adapter=name)
        if name == CURVE_ADAPTER_DIR:
            adapters[name] = _load_pruned_curve(adir, model, num_blocks, n_refiner,
                                                stage_dir, table)
            continue
        cfg_file = adir / "adapter_config.json"
        if not cfg_file.is_file():
            cfg_file = adir / "adapter_spec.json"     # 插件命名容忍，同口径
        weights_file = adir / "adapter_model.safetensors"
        if not cfg_file.is_file() or not weights_file.is_file():
            _invalid(f"adapter {name} 缺 adapter_config.json/adapter_spec.json 或 "
                     f"adapter_model.safetensors", stage=str(stage_dir), adapter=name)
        try:
            acfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            _invalid(f"adapter {name} 配置解析失败：{exc}", stage=str(stage_dir), adapter=name)
        if acfg.get("type") != "lora":
            _invalid(f"adapter {name} type={acfg.get('type')!r} ≠ lora", stage=str(stage_dir),
                     adapter=name)
        with safe_open(str(weights_file), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            parsed = _parse_adapter_keys(keys, name)
            targets = (acfg.get("config") or acfg).get("targets") or []
            expected_mods = expand_adapter_targets(targets, num_blocks, n_refiner)
            missing = sorted(expected_mods - set(parsed))
            extra = sorted(set(parsed) - expected_mods)
            if missing or extra:
                _invalid(f"adapter {name} 键集与 targets 展开不符（期望 {len(expected_mods)} 模块）："
                         f"缺 {len(missing)}（前 3：{missing[:3]}）、多 {len(extra)}（前 3：{extra[:3]}）"
                         f"——缺键 = 半截 adapter，多键 = 未验收形态，都显式拒",
                         stage=str(stage_dir), adapter=name,
                         missing=missing[:12], extra=extra[:12])
            plan = []
            for mod in sorted(parsed):
                skel_path = skeleton_module_path(mod)
                try:
                    module = model.get_submodule(skel_path)
                except AttributeError:
                    _invalid(f"adapter {name} 模块 {mod} 在骨架上不存在（{skel_path}）",
                             stage=str(stage_dir), adapter=name, module=mod)
                weight = _current_weight(module)
                if weight is None:
                    _invalid(f"adapter {name} 目标 {skel_path} 骨架上没有权重",
                             stage=str(stage_dir), adapter=name, module=skel_path)
                out_f, in_f = tuple(weight.shape)
                rank = _module_rank(acfg, mod)
                a_shape = tuple(f.get_slice(parsed[mod]["A"]).get_shape())
                b_shape = tuple(f.get_slice(parsed[mod]["B"]).get_shape())
                if a_shape != (rank, in_f) or b_shape != (out_f, rank):
                    _invalid(f"adapter {name} 模块 {skel_path}：LoRA 形状与骨架不符"
                             f"（A {a_shape} / B {b_shape} / weight {(out_f, in_f)} / rank {rank}）"
                             f"——基座与 adapter 不配对（典型：pruned 骨架 adaln/norm_out 入维 8 "
                             f"对标准 adapter 入维 2688，r0-survey §2.4）",
                             stage=str(stage_dir), adapter=name, module=skel_path,
                             a=list(a_shape), b=list(b_shape), weight=[out_f, in_f], rank=rank)
                plan.append({"module": skel_path, "adapter_mod": mod,
                             "a_key": parsed[mod]["A"], "b_key": parsed[mod]["B"],
                             "scale": float(_per_module_scale(acfg, mod)), "rank": rank})
        adapters[name] = {"path": str(weights_file), "cfg": acfg, "plan": plan}

    return {"dir": str(stage_dir), "name": stage_dir.name, "cfg": cfg,
            "num_blocks": num_blocks, "n_refiner": n_refiner,
            "heads": heads, "head_dim": head_dim, "hidden": hidden, "lin_dim": lin_dim,
            "branch_path": str(branch_path), "branches": branches, "adapters": adapters,
            "pruned": pruned}


# stage 描述子缓存（插件 spec._CACHE 同纪律）：键 = (目录, 骨架事实)，值 = (mtime 戳, stage)。
# 会话连发 VDN 请求不重跑阶段一校验/curve 逆向（~1.1GB 张量运算）；任何件更新 = 戳变 =
# 立即重校验。骨架事实（块数/refiner 数/pruned 档）进键——不同骨架类型绝不共享条目
# （模型对象 id 不用：GC 后 id 复用会串条目）。
_STAGE_CACHE = {}


def load_vdn_stage_cached(stage_dir, model):
    """`load_vdn_stage` 的 mtime 戳缓存版（家族 apply_vdn 钩子消费）。"""
    root = Path(str(stage_dir))
    files = [root / "model_spec.json",
             root / "linear_branch" / "model.safetensors"]
    for ad in ("default", "turbo", "turbo_pruned_curve_fl2va"):
        d = root / "adapters" / ad
        files += [d / "adapter_config.json", d / "adapter_spec.json",
                  d / "adapter_model.safetensors",
                  d / "adapter_model.safetensors.manifest.json"]
    stamp = []
    for f in files:
        try:
            st = f.stat()
            stamp.append((str(f), st.st_mtime_ns, st.st_size))
        except OSError:
            stamp.append((str(f), -1, -1))
    pruned, _table = skeleton_is_pruned(model)
    facts = (len(model.transformer_blocks), len(model.token_refiner.refiner_blocks),
             pruned)
    key = (str(root), facts)
    hit = _STAGE_CACHE.get(key)
    if hit is not None and hit[0] == tuple(stamp):
        return hit[1]
    stage = load_vdn_stage(root, model)
    _STAGE_CACHE[key] = (tuple(stamp), stage)
    return stage


# ---------------------------------------------------------------- 布局派生 --

class VDNLayout:
    """逐请求发布一次的打包序列几何（插件 VDNLayout 移植；bounds/full_cover 由调用方
    用 vendor window 件预算后传入——VDNLayout 自身保持纯数据）。"""

    __slots__ = ("video_start", "video_end", "num_frames", "tokens_per_frame",
                 "frame_size", "text_start", "text_len", "bounds", "full_cover",
                 "seq_len", "anchor_frames")

    def __init__(self, video_start, video_end, num_frames, tokens_per_frame,
                 frame_size, text_start, text_len, seq_len, bounds, full_cover,
                 anchor_frames):
        self.video_start = video_start
        self.video_end = video_end
        self.num_frames = num_frames
        self.tokens_per_frame = tokens_per_frame
        self.frame_size = frame_size
        self.text_start = text_start
        self.text_len = text_len
        self.bounds = bounds
        self.full_cover = full_cover
        self.seq_len = seq_len
        self.anchor_frames = anchor_frames


def layout_from_cond(cond, cfg):
    """家族 cond → VDNLayout（替代插件的 PackedLayout 读取：neolab 的打包几何本来
    就在 cond 里，家族拥有模型调用 → 不需要 wrapper 机制，D4）。

    v1 几何契约（显式拒，不静默）：视频行连续（t2va 无锚点 = 连续尾段）且行数 ==
    lt×tokens_per_frame；文本行连续。锚点/参考几何（n_cond_v>0 或行序交错）在
    validate_request 层已拒（R2），这里再兜一道——漏网的几何 = 窗口账算错 = 显式失败。

    cond 结构 = 家族 `condition()` 的真实返回：`video_indices` 顶层（CPU）、
    `text_indices`/`position_ids` 在 `cond["layout"]` 下（device）。
    """
    from neolab.parts.h3.vdn_vendor import import_vdn_modules
    _, window = import_vdn_modules()

    lt, lh, lw = cond["grid"]
    tokens_per_frame = (lh // 2) * (lw // 2)
    vi = cond["video_indices"]
    ti = cond["layout"]["text_indices"]
    video_start, video_end = int(vi.min()), int(vi.max()) + 1
    n_video = int(vi.numel())
    if video_end - video_start != n_video:
        raise EngineError(
            "vdn_pairing_violation",
            "视频行不连续——v1 只接受连续视频段（t2va 无锚点几何）；窗口账按连续跨度算",
            details={"video_rows": n_video, "span": video_end - video_start})
    if n_video != lt * tokens_per_frame:
        raise EngineError(
            "vdn_pairing_violation",
            f"视频行数 {n_video} ≠ latent 帧 {lt} × 每帧 token {tokens_per_frame}——"
            f"锚点/参考条件行混进了视频段（n_cond_v={cond.get('n_cond_v')}），"
            f"VDN 训练只覆盖 t2va 风格布局，v1 显式拒（R4 再议）",
            details={"video_rows": n_video, "lt": lt, "tokens_per_frame": tokens_per_frame,
                     "n_cond_v": cond.get("n_cond_v")})
    text_start, text_len = int(ti.min()), int(ti.numel())
    if int(ti.max()) + 1 - text_start != text_len:
        raise EngineError("vdn_pairing_violation", "文本行不连续——布局派生失败，显式拒",
                          details={"text_rows": text_len})
    seq_len = int(cond["layout"]["position_ids"].shape[0])
    bounds = window.window_bounds(lt, cfg["radius"], cfg["chunk"])
    full_cover = window.full_coverage(bounds, lt)
    key = (seq_len, lt, tokens_per_frame, full_cover)
    if key not in _LAYOUT_LOG_SEEN:
        _LAYOUT_LOG_SEEN.add(key)
        _log.info("[vdn] layout: seq %d rows, video [%d, %d), F=%d, S=%d, frame %s, "
                  "text %d rows, window %s", seq_len, video_start, video_end, lt,
                  tokens_per_frame, (lh // 2, lw // 2), text_len,
                  "dense (full cover)" if full_cover else bounds[0])
    return VDNLayout(video_start, video_end, lt, tokens_per_frame, (lh // 2, lw // 2),
                     text_start, text_len, seq_len, bounds, full_cover, cfg["anchor_frames"])


def publish_layout(state, cond):
    """家族在采样前调用（prepare_streams 腿，R2 接线）：把逐请求几何发布进补丁状态。"""
    state.layout = layout_from_cond(cond, state.cfg)
    return state.layout


# ---------------------------------------------------------------- 运行状态 --

class VDNState:
    """一次 attach 拥有的一切：cfg、逐块分支、逐请求布局、merge 计划与访问态
    （插件 VDNState 移植适配；prefetcher/cache_gpu 留选项位，v1 同步取数）。"""

    def __init__(self, name, cfg, branches, num_heads, head_dim, device, refs):
        self.name = name
        self.cfg = cfg
        self.branches = branches            # [num_blocks] LinearBranch
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device
        self.refs = refs                    # attach 期捕获的重件引用（diffusers/vendor）
        self.layout = None                  # publish_layout 逐请求发布
        self.cache_gpu = False              # R3+ 选项（branch 常驻显存）
        self.retain_buffers = True          #  retained scratch/bank（24GB 卡余量足）
        self.linear_enabled = True          # 节点级开关：spec 无此字段，v1 恒开
        self.softmax_backend = "grouped"    # flex 请求在家族校验层拒（N2）
        self._gpu_cache = {}
        self._act = None                    # 逐几何激活 scratch（raw q/k/v 副本）
        self._act_key = None
        self._merge_visits = {}             # {id(target): [(module, entry)]} 本次访问
        self.merge_plan_by_target = {}      # {id(target): [entry]} attach 期建
        self.plan_targets = []              # merge 钩子挂载的顶层模块（去重）
        self.hook_handles = []
        self.processor_entries = []
        self.forwards = 0

    def act_scratch(self, video_rows, text_rows, device, dtype):
        """线性支要读的 raw（pre-QK-norm、pre-RoPE）q/k/v 副本。retained 模式：
        一套缓冲跨块复用、每块 readout 后丢弃（allocator 再服务，恒一套活跃）；
        transient 模式（VRAM 压力）：逐块新配。分支只读不写这些缓冲。"""
        key = (video_rows, text_rows, self.num_heads, self.head_dim, str(device), dtype)
        if not self.retain_buffers:
            shape = (video_rows, self.num_heads, self.head_dim)
            tshape = (text_rows, self.num_heads, self.head_dim)
            return {"q": torch.empty(shape, device=device, dtype=dtype),
                    "k": torch.empty(shape, device=device, dtype=dtype),
                    "v": torch.empty(shape, device=device, dtype=dtype),
                    "tk": torch.empty(tshape, device=device, dtype=dtype),
                    "tv": torch.empty(tshape, device=device, dtype=dtype)}
        if self._act is None or self._act_key != key:
            shape = (video_rows, self.num_heads, self.head_dim)
            tshape = (text_rows, self.num_heads, self.head_dim)
            self._act = {"q": torch.empty(shape, device=device, dtype=dtype),
                         "k": torch.empty(shape, device=device, dtype=dtype),
                         "v": torch.empty(shape, device=device, dtype=dtype),
                         "tk": torch.empty(tshape, device=device, dtype=dtype),
                         "tv": torch.empty(tshape, device=device, dtype=dtype)}
            self._act_key = key
        return self._act

    def weights_on(self, index, device, dtype):
        """第 index 块的分支权重 → 目标设备/dtype（v1 同步逐访问 resolve：mmap 页缓存
        热读 ~80MB/块；prefetcher 单块前瞻 = R3+ 选项，cache_gpu 常驻 = R3+ 选项）。"""
        w = self.branches[index].w
        if self.cache_gpu:
            key = (index, str(device), str(dtype))
            hit = self._gpu_cache.get(key)
            if hit is None:
                hit = {k: self._resolve(t, device, dtype) for k, t in w.items()}
                self._gpu_cache[key] = hit
            return hit
        return {k: self._resolve(t, device, dtype) for k, t in w.items()}

    @staticmethod
    def _resolve(t, device, dtype):
        resolve = getattr(t, "resolve", None)
        if resolve is not None:
            return resolve(device, dtype)     # 盘上描述子：mmap 直读上卡
        return t.to(device=device, dtype=dtype)


# ---------------------------------------------------------------- VDN 处理器 --

class VDNProcessor:
    """逐块 VDN 注意力处理器（插件 make_vdn_forward 的 diffusers 骨架重写，D4）。

    语义 = 官方 hybrid：
        softmax_out = window_softmax(roped q, k, v)     # 局部帧 + globals（精确 SDPA）
        out         = out_proj(softmax_gate(x) * softmax_out)
        out[video] += to_out_linear(branch(video rows))  # 窗口看不见的Everything
    full-cover（短 clip 窗口全覆盖）= dense 回退（骨架 base 语义：dispatch_attention_fn +
    ambient backend 上下文，与 MiniMaxH3AttnProcessor 逐位同参）+ 门仍生效 + 线性支
    不激活（避免双重计数——插件同口径）。v 不 clone（窗口路径 index_select 自带拷贝，
    dense 路径 view 已连续）。"""

    _attention_backend = None      # dispatch 读 ambient attention_backend 上下文（家族热路径）
    _parallel_config = None

    def __init__(self, state, block_index):
        self.state = state
        self.block_index = block_index

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        state = self.state
        lay = state.layout
        if lay is None:
            raise EngineError(
                "vdn_pairing_violation",
                "VDN 布局未发布——attach/publish 生命周期失配（publish_layout 必须在采样前跑）；"
                "显式拒，不静默回退基座注意力")
        if hidden_states.shape[0] != 1:
            raise EngineError("vdn_pairing_violation",
                              f"VDN 只接受 batch=1（实得 {hidden_states.shape[0]}）——"
                              f"打包序列几何按单请求算", details={"batch": hidden_states.shape[0]})
        x = hidden_states[0]                                  # [S, D]
        s = x.shape[0]
        if s != lay.seq_len:
            raise EngineError(
                "vdn_pairing_violation",
                f"序列长 {s} ≠ 发布布局 {lay.seq_len}——布局陈旧（会话复用泄漏？），显式拒",
                details={"seq": s, "layout_seq": lay.seq_len})
        branch = state.branches[self.block_index]
        heads, head_dim = attn.heads, attn.head_dim
        F = state.refs["F"]

        q = attn.to_q(x)
        k = attn.to_k(x)
        v = attn.to_v(x)
        v = v.view(s, heads, head_dim)
        q_raw = q.view(s, heads, head_dim)
        k_raw = k.view(s, heads, head_dim)

        window_active = not lay.full_cover
        linear_active = window_active and state.linear_enabled
        q_raw_video = k_raw_video = v_video = None
        text_x = text_k_raw = text_v_raw = None
        buf = None
        if linear_active:
            v_s, e_s = lay.video_start, lay.video_end
            buf = state.act_scratch(e_s - v_s,
                                    lay.text_len if branch.enable_text_state else 0,
                                    x.device, x.dtype)
            q_raw_video = buf["q"].copy_(q_raw[v_s:e_s])
            k_raw_video = buf["k"].copy_(k_raw[v_s:e_s])
            v_video = buf["v"].copy_(v[v_s:e_s])
            if branch.enable_text_state and lay.text_len:
                t_a, t_b = lay.text_start, lay.text_start + lay.text_len
                text_x = x[t_a:t_b]
                text_k_raw = buf["tk"].copy_(k_raw[t_a:t_b])
                text_v_raw = buf["tv"].copy_(v[t_a:t_b])

        query = attn.norm_q(q_raw)
        key = attn.norm_k(k_raw)
        if rotary_emb is not None:
            cos, sin = rotary_emb
            query = state.refs["apply_rotary"](query.unsqueeze(0), cos, sin)[0]
            key = state.refs["apply_rotary"](key.unsqueeze(0), cos, sin)[0]

        if window_active:
            # 只走精确 SDPA（插件纪律；vendor grouped 路径，transformer_options=None）
            softmax_out = state.refs["window_softmax_grouped"](
                query, key, v, lay.video_start, lay.video_end, lay.num_frames,
                lay.tokens_per_frame, lay.bounds, head_dim ** -0.5,
                anchor_frames=state.cfg["anchor_frames"],
                retain_buffers=state.retain_buffers)
        else:
            out4 = state.refs["dispatch"](
                query.unsqueeze(0), key.unsqueeze(0), v.unsqueeze(0),
                attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
                backend=self._attention_backend, parallel_config=self._parallel_config)
            softmax_out = out4[0]
        # roped/raw 投影到这里已死（H3 量级 ~GiB 级视图链）——先放，再门/out_proj/支
        del q, k, v, q_raw, k_raw, query, key

        w = state.weights_on(self.block_index, x.device, x.dtype)
        cfg = state.cfg
        if cfg["enable_softmax_gate"]:
            gate = torch.sigmoid(F.linear(x, w["softmax_gate.up.weight"],
                                          w["softmax_gate.up.bias"]))
            flat = (softmax_out * gate.view(s, heads, 1).to(softmax_out.dtype)).reshape(s, -1)
        else:
            flat = softmax_out.reshape(s, -1)
        out = attn.to_out[0](flat.type_as(x))
        del softmax_out, flat

        if linear_active:
            readout = branch.readout(
                w, x[lay.video_start:lay.video_end], q_raw_video, k_raw_video,
                v_video, lay.num_frames, lay.tokens_per_frame, lay.bounds,
                frame_size=lay.frame_size, text_x=text_x, text_k_raw=text_k_raw,
                text_v_raw=text_v_raw, skip_ends=(cfg["anchor_frames"] == "both"))
            # readout 是 scratch 的最后消费者——释放（allocator 下块再服务，插件同口径）
            state._act = None
            del buf, q_raw_video, k_raw_video, v_video, text_k_raw, text_v_raw
            out[lay.video_start:lay.video_end] += F.linear(readout.type_as(x),
                                                           w["to_out_linear.weight"])
        state.forwards += 1
        return out.unsqueeze(0)                               # [1, S, D]（块残差加回）


# ---------------------------------------------------------------- 惰性 merge --

def _target_of(module_path, model):
    """merge 目标 → 所属流式顶层模块（钩子粒度与 dit.py 流式块表一致：
    transformer_blocks[i] / token_refiner / norm_out）。"""
    head = module_path.split(".", 1)[0]
    if head == "transformer_blocks":
        idx = int(module_path.split(".", 2)[1])
        return model.transformer_blocks[idx]
    return getattr(model, head)


def merge_pre_hook(state):
    def pre(mod, inputs):
        entries = state.merge_plan_by_target.get(id(mod))
        if not entries:
            return
        from comfy_kitchen.tensor.base import QuantizedTensor
        dev = state.device
        visit = []
        for e in entries:
            module = e["module"]
            if e["mode"] == "qt":
                cur = module.__dict__.get("weight")
                if not isinstance(cur, QuantizedTensor):
                    raise EngineError(
                        "vdn_checkpoint_invalid",
                        f"{e['module']}：访问期期望 QT 权重，实得 {type(cur).__name__}"
                        f"——流式/生命周期失配，显式拒", details={"module": e["module"]})
                base = cur.dequantize()                 # bf16 上卡（qt pre 已搬）
            else:
                if module.__dict__.get("weight") is not None:
                    raise EngineError(
                        "vdn_checkpoint_invalid",
                        f"{e['module']}：影子权重已在位——pre 跑了两次而 post 没跑"
                        f"（中断残留？），显式拒", details={"module": e["module"]})
                base = module._parameters["weight"].detach()
            # fp32 累加缓冲必须新配：base.float() 对 fp32 目标返回同一存储，
            # add_ 会原地打脏原件（单测实锤的潜在 bug）——empty_like+copy 一步到位
            acc = torch.empty_like(base, dtype=torch.float32)
            acc.copy_(base)
            for (a, b, scale) in e["deltas"]:
                # A/B 常驻 = 盘上 dtype（BF16）：H2D 走 bf16（流量减半），GPU 升 fp32
                # 无损（bf16→fp32 精确），delta 累加在 fp32 岛里做
                tmp = torch.matmul(b.to(dev).float(), a.to(dev).float())
                acc.add_(tmp, alpha=scale)
                del tmp
            merged = acc.to(base.dtype)
            del acc
            module.__dict__["weight"] = merged          # 影子（实例字典优先解析）
            if e.get("bias_delta") is not None:
                bp = module._parameters.get("bias")
                if bp is None:
                    raise EngineError(
                        "vdn_checkpoint_invalid",
                        f"{e['module_path']}：bias_delta 需要目标带 bias，骨架没有——显式拒",
                        details={"module": e["module_path"]})
                if "bias" in module.__dict__:
                    raise EngineError(
                        "vdn_checkpoint_invalid",
                        f"{e['module_path']}：bias 影子已在位——pre 跑了两次而 post 没跑"
                        f"（中断残留？），显式拒", details={"module": e["module_path"]})
                module.__dict__["bias"] = (bp.detach().float()
                                           + e["bias_delta"].to(dev).float()).to(bp.dtype)
            visit.append((module, e))
        state._merge_visits[id(mod)] = visit
    return pre


def merge_post_hook(state):
    def post(mod, inputs, output):
        for (module, e) in state._merge_visits.pop(id(mod), ()):
            if e["mode"] == "qt":
                module.__dict__["weight"] = e["original"]   # attach 期 CPU QT 引用
            else:
                module.__dict__.pop("weight", None)         # 回 _parameters 原件（未动过）
            if e.get("bias_delta") is not None:
                module.__dict__.pop("bias", None)           # bias 影子同机制还原
    return post


# ---------------------------------------------------------------- 装配/释放 --

def attach_vdn(model, stage, device="cuda", state=None):
    """阶段二：把 VDN stage 挂到模型上（VDN processor × 50 块 + 惰性 merge 钩子）。

    **零权重改动**：merge 是逐块逐访问的（pre 物化影子 / post 还原），attach 期只装
    处理器与钩子、建 merge 计划（A/B 盘上 dtype 常驻 ~1.1GB；curve 件已在 load 期
    逆向常驻）。两阶段纪律：本函数异常自回滚（release_vdn 扫描幂等）后抛；校验失败
    的路在 load_vdn_stage（阶段一）。返回 (state, stats)。
    """
    from neolab.parts.h3.vdn_vendor import import_vdn_modules
    from safetensors import safe_open

    branch_mod, window_mod = import_vdn_modules()
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

    refs = {"apply_rotary": _apply_rotary_emb, "dispatch": dispatch_attention_fn,
            "window_softmax_grouped": window_mod.window_softmax_grouped,
            "F": torch.nn.functional}
    num_blocks = len(model.transformer_blocks)
    n_refiner = len(model.token_refiner.refiner_blocks)
    if (num_blocks, n_refiner) != (stage["num_blocks"], stage["n_refiner"]):
        _invalid(f"骨架块数漂移：attach 期 {num_blocks}+{n_refiner} ≠ 校验期 "
                 f"{stage['num_blocks']}+{stage['n_refiner']}", stage=stage["dir"])

    st = state if state is not None else VDNState(
        name=stage["name"], cfg=stage["cfg"],
        branches=[branch_mod.LinearBranch(
            stage["branches"][i], stage["heads"], stage["head_dim"],
            delta_rule=stage["cfg"]["delta_rule"], bridge=stage["cfg"]["bridge"],
            a_fp32=stage["cfg"]["a_fp32"], short_conv=stage["cfg"]["short_conv"],
            enable_text_state=stage["cfg"]["enable_text_state"], retain_buffers=True)
            for i in range(num_blocks)],
        num_heads=stage["heads"], head_dim=stage["head_dim"], device=device, refs=refs)
    if state is not None and len(st.branches) != num_blocks:
        _invalid("传入 state 的分支数与骨架块数不符", stage=stage["dir"])

    try:
        # ---- RAM 余量门（一般用户机器口径）：VDN 净增量 = adapter 常驻 + 余量。
        #      基座 ~32GB 是装载期已付的既有成本；branch 4GB 是 mmap 页缓存（可回收）。
        adapter_bytes = sum(Path(a["path"]).stat().st_size
                            for a in stage["adapters"].values())
        headroom_mb = _ram_headroom_mb()
        need_mb = adapter_bytes // (1024 * 1024) + _VDN_RAM_MARGIN_MB
        if headroom_mb is not None and headroom_mb < need_mb:
            raise EngineError(
                "ram_insufficient",
                f"VDN 增量内存余量不足：可用 {headroom_mb}MB < 需要 {need_mb}MB"
                f"（adapter 常驻 {adapter_bytes / 2**30:.2f}GB + "
                f"{_VDN_RAM_MARGIN_MB}MB 余量）——全量 fl2va 基座上的 VDN 是 ~34GB "
                f"内存档能力（基座本身是大头、既有约束）；请关闭其它内存占用后重试",
                details={"headroom_mb": headroom_mb, "need_mb": need_mb,
                         "adapter_bytes": adapter_bytes})

        # ---- merge 计划：A/B 盘上 dtype 常驻（真件 BF16——常驻=盘上，访问期 GPU 升
        #      fp32 无损）+ 骨架形状复核 + 原件捕获。curve 件（resident=True）的张量
        #      已在 load 期逆向常驻；标准件按键 attach 期读取。----
        from comfy_kitchen.tensor.base import QuantizedTensor
        plan_by_target = {}

        def add_entries(entries, get_ab):
            for e in entries:
                module = model.get_submodule(e["module"])
                weight = _current_weight(module)
                out_f, in_f = tuple(weight.shape)
                a, b = get_ab(e)
                if tuple(a.shape) != (e["rank"], in_f) or tuple(b.shape) != (out_f, e["rank"]):
                    raise EngineError(
                        "adapter_shape_mismatch",
                        f"{e['module']}：attach 期形状复核失败（A {tuple(a.shape)} / "
                        f"B {tuple(b.shape)} / weight {(out_f, in_f)}）",
                        details={"module": e["module"]})
                target = _target_of(e["module"], model)
                bucket = plan_by_target.setdefault(id(target), [])
                ent = next((x for x in bucket if x["module"] is module), None)
                if ent is None:
                    original = weight
                    if isinstance(original, QuantizedTensor):
                        mode = "qt"
                        if original.device.type != "cpu":
                            raise EngineError(
                                "vdn_checkpoint_invalid",
                                f"{e['module']}：QT 原件不在 CPU（{original.device}）——"
                                f"流式不变量破坏（块应在 buffer 侧），显式拒",
                                details={"module": e["module"]})
                    else:
                        mode = "shadow"
                    ent = {"module": module, "module_path": e["module"], "mode": mode,
                           "original": original if mode == "qt" else None,
                           "bias_delta": e.get("bias_delta"),
                           "deltas": []}
                    bucket.append(ent)
                elif ent["bias_delta"] is None and e.get("bias_delta") is not None:
                    ent["bias_delta"] = e["bias_delta"]
                ent["deltas"].append((a, b, e["scale"]))

        for adir in sorted(stage["adapters"]):          # default → turbo（插件 sorted 序）
            adapter = stage["adapters"][adir]
            if adapter.get("resident", False):
                add_entries(adapter["plan"], lambda e: (e["a"], e["b"]))
            else:
                with safe_open(adapter["path"], framework="pt", device="cpu") as f:
                    add_entries(adapter["plan"],
                                lambda e: (f.get_tensor(e["a_key"]), f.get_tensor(e["b_key"])))
        st.merge_plan_by_target = plan_by_target

        # ---- VDN processor × transformer blocks（refiner/norm_out 只吃 merge 权重，
        #      注意力走 base——插件同口径：object patch 只打 diffusion blocks）----
        for i, block in enumerate(model.transformer_blocks):
            attn = block.attn
            original = attn.processor
            attn.set_processor(VDNProcessor(st, i))
            st.processor_entries.append({"attn": attn, "processor": original})

        # ---- 惰性 merge 钩子（注册序在 qt 流式钩子之后：pre = qt→vdn，post = qt→vdn）----
        st.plan_targets = _targets_from_plan(plan_by_target, model)
        pre, post = merge_pre_hook(st), merge_post_hook(st)
        for target in st.plan_targets:
            st.hook_handles.append(target.register_forward_pre_hook(pre))
            st.hook_handles.append(target.register_forward_hook(post))
    except BaseException:
        release_vdn(model, st)
        raise

    stats = {"stage": stage["name"], "branch_blocks": num_blocks,
             "adapters": {n: len(a["plan"]) for n, a in stage["adapters"].items()},
             "merge_targets": sum(len(v) for v in plan_by_target.values()),
             "adapter_resident_bytes": adapter_bytes,
             "pruned": bool(stage.get("pruned")),
             "bias_deltas": sum(1 for v in plan_by_target.values()
                                for e in v if e.get("bias_delta") is not None),
             "processors": num_blocks}
    return st, stats


def _targets_from_plan(plan_by_target, model):
    """计划里的 target 模块引用（去重、保持 transformer_blocks → refiner → norm_out 序）。"""
    seen, out = set(), []
    for entries in plan_by_target.values():
        for e in entries:
            t = _target_of(e["module_path"], model)
            if id(t) not in seen:
                seen.add(id(t))
                out.append(t)
    return out


def release_vdn(model, state):
    """还原 attach_vdn 的全部改动（会话复用零残留；幂等——中断残留也扫得平）。

    顺序：merge 扫描还原（QT 回 CPU 原件 / 影子 pop）→ 卸钩 → 逆序还原处理器 →
    清布局/scratch/缓存 → vendor 缓存清理（VRAM 卫生，插件中断纪律）。
    权重从未被持久改动（惰性 merge 构造性保证），扫描只是把中断现场扫平。
    返回还原条目数。
    """
    if state is None:
        return 0
    n = 0
    for entries in state.merge_plan_by_target.values():
        for e in entries:
            if e["mode"] == "qt":
                e["module"].__dict__["weight"] = e["original"]
            else:
                e["module"].__dict__.pop("weight", None)
            if e.get("bias_delta") is not None:
                e["module"].__dict__.pop("bias", None)
            n += 1
    state._merge_visits.clear()
    for h in state.hook_handles:
        h.remove()
    state.hook_handles.clear()
    for item in reversed(state.processor_entries):
        item["attn"].set_processor(item["processor"])
    state.processor_entries.clear()
    state.layout = None
    state._act = None
    state._act_key = None
    state._gpu_cache.clear()
    state.merge_plan_by_target.clear()
    from neolab.parts.h3.vdn_vendor import import_vdn_modules
    branch_mod, window_mod = import_vdn_modules()
    branch_mod.clear_scan_banks()
    window_mod.clear_window_state()
    return n
