"""Plato Keys：把小号 Qwen3-VL donor 条件器的 hidden 投影进 H3 的 5120-d 条件空间。

动机（借 tela / ComfyUI-PlatoKeys 的**思路**，实现自研、Apache 口径）：H3 的 32B 条件器
（`qwen3vl_32b_minimax_h3_int8_convrot`，~25GB，conditioning = 第 50 层未归一化 hidden，
5120-d）太大。换 4B/8B donor（hidden 2560/4096，盘上 4.9/8.7GB）出一个 41-84MB 的仿射
key，把 donor hidden 投进 5120-d 目标空间顶替 32B 产出 —— 磁盘 -80%+、冷 prompt 编码快数倍。

key 格式（Standard/Ridge schema，与 ComfyUI-PlatoKeys / tela 互通）：
    weight [d_target, d_source]   文本支仿射矩阵（donor -> target）
    mu_x   [d_source]             donor 均值（中心化）
    mu_y   [d_target]             target 均值
    weight_vision / mu_x_vision / mu_y_vision   视觉支仿射（可选，同形第二套）
投影：`projected = (hidden - mu_x) @ weight.T + mu_y`（hidden [..., d_source] -> [..., d_target]）。

视觉支：apply 带逐行 tags（与 hidden 行数同长）时按模态路由 —— tag==0（视觉块行：fl2va 锚点 /
ref2va 参考，与生产 `text_token_tags` 同约定）走 vision 仿射、其余走文本仿射；tags=None = 全走
文本支（纯文本 conditioning 口径）。**key 无 vision 分量而 tags 含 0 = 显式拒**（不像 tela
那样把视觉行静默走文本仿射投错）。

标定 = 闭式 float64 ridge（`ridge_solve`）：在同一批 prompt 上跑 donor + target 收 hidden，
解 `W = (Xc^T Xc + λI)^-1 Xc^T Yc`（Xc/Yc 为去均值）；视觉支是独立的第二套 ridge（语料里带
参考图的条目供视觉行）。**真标定要 GPU**（32B target ≈ 25GB + donor），见
`tools/calibrate_plato_key.py`；本模块只承载数学与 IO，合成数据可全程 CPU 单测。

口径边界：Procrustes schema 是后续面（遇到显式拒、不静默投错）；token0_sink（tela 的可选
row-0 sink 替换）不引入 —— 本引擎 conditioning 口径本就不做 sink 替换。
"""
from __future__ import annotations

from pathlib import Path

import torch

# 投影 schema 词表：ridge = 本工具产出的仿射 key；procrustes = tela/ComfyUI 另一种（R/means/scale）。
SCHEMA_RIDGE = "ridge"
SCHEMA_PROCRUSTES = "procrustes"

# 视觉支张量名（tela / ComfyUI-PlatoKeys 标准名，key 互通靠它）
VISION_WEIGHT = "weight_vision"
VISION_MU_X = "mu_x_vision"
VISION_MU_Y = "mu_y_vision"


def has_vision(key):
    """key 是否带视觉支（按标准名张量在不在判，与 tela 的 has_vision 同口径）。"""
    return VISION_WEIGHT in key


def ridge_solve(x, y, lam=1e-3):
    """闭式 float64 ridge 回归：`y ≈ (x - mu_x) @ W + mu_y`。

    x [N, d_source]、y [N, d_target]（同一批 token 逐行对齐的 donor / target hidden）->
    (weight [d_target, d_source], mu_x [d_source], mu_y [d_target])，回 fp32。

    解：去均值后 `W_solve = (Xc^T Xc + λI)^-1 Xc^T Yc`（[d_source, d_target]），
    weight = W_solve.T。λ 是 Tikhonov 阻尼（防 Xc^T Xc 奇异；donor/target 维数差大时尤要）。
    全程 float64 解、收尾降 fp32 —— ridge 矩阵条件数可能很差，fp32 直接解会炸。
    """
    x = x.detach().to(torch.float64).cpu()
    y = y.detach().to(torch.float64).cpu()
    if x.dim() != 2 or y.dim() != 2:
        raise ValueError(f"ridge_solve 要 2-D [N, d]，收到 x{tuple(x.shape)} y{tuple(y.shape)}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"ridge_solve 行数不齐：x {x.shape[0]} vs y {y.shape[0]}（token 未逐行对齐）")
    n, d_source = x.shape
    d_target = y.shape[1]
    if n <= 1:
        raise ValueError(f"ridge_solve 至少要 2 行（N={n}），解不出仿射")
    mu_x = x.mean(dim=0)
    mu_y = y.mean(dim=0)
    xc = x - mu_x
    yc = y - mu_y
    gram = xc.T @ xc + float(lam) * torch.eye(d_source, dtype=torch.float64)
    rhs = xc.T @ yc
    # solve(gram, rhs) = gram^-1 rhs；gram 对称正定（+λI），用 solve 不用 inv（数值更稳）
    w_solve = torch.linalg.solve(gram, rhs)          # [d_source, d_target]
    weight = w_solve.T.contiguous()                   # [d_target, d_source]
    return weight.to(torch.float32), mu_x.to(torch.float32), mu_y.to(torch.float32)


def apply_plato_key(hidden, key, tags=None):
    """donor hidden [..., d_source] -> target 条件 [..., d_target]（按 key schema 投影）。

    ridge：`(hidden - mu_x) @ weight.T + mu_y`。tags = 逐行模态标签（list/tensor，与 hidden
    行数同长；生产口径 tag==0 = 视觉块行）：
      - tags=None：全部行走文本仿射（纯文本 conditioning 口径）；
      - key 带 vision 分量：tag==0 行走 `weight_vision` 仿射、其余行走文本仿射；
      - key **无** vision 分量而 tags 含 0：显式 ValueError（视觉行不静默投错）。
    procrustes：`(hidden - donor_mean) @ R * scale + target_mean`（v1 显式拒，不静默投错 ——
    见模块 docstring 的口径边界）。dtype 跟随 hidden（bf16 推理时 key 升 bf16 再乘，
    避免 fp32/bf16 混乘报错）。
    """
    schema = key.get("schema", SCHEMA_RIDGE)
    if schema == SCHEMA_PROCRUSTES:
        raise NotImplementedError(
            "plato procrustes schema 的 apply 是后续面（v1 只走 ridge）；"
            "请用 ridge 标定的 key，或扩展本函数实现 R/means/scale 投影")
    # key 张量常驻宿主（safetensors 读出来在 cpu），而 hidden 在卡上：dtype 与 device
    # 都要跟随 hidden，否则 (hidden - mu_x) 混 device 显式炸（真机实测）。
    weight = key["weight"].to(device=hidden.device, dtype=hidden.dtype)   # [d_target, d_source]
    mu_x = key["mu_x"].to(device=hidden.device, dtype=hidden.dtype)       # [d_source]
    mu_y = key["mu_y"].to(device=hidden.device, dtype=hidden.dtype)       # [d_target]
    d_source = weight.shape[1]
    if hidden.shape[-1] != d_source:
        raise ValueError(
            f"plato 投影维数不合：hidden 末维 {hidden.shape[-1]} != key d_source {d_source}"
            f"（donor 与 key 不是同一发）")
    if tags is None:
        return (hidden - mu_x) @ weight.T + mu_y
    if hidden.dim() < 2:
        raise ValueError("plato 带 tags 投影要 hidden 有行维（shape [..., rows, d]）")
    tag_list = tags.tolist() if torch.is_tensor(tags) else [int(t) for t in tags]
    rows = hidden.shape[-2]
    if len(tag_list) != rows:
        raise ValueError(f"plato tag 数 {len(tag_list)} != hidden 行数 {rows}")
    is_vis = torch.tensor([t == 0 for t in tag_list], device=hidden.device)
    out = torch.empty((*hidden.shape[:-1], weight.shape[0]),
                      dtype=hidden.dtype, device=hidden.device)
    m_text = ~is_vis
    if bool(m_text.any()):
        out[..., m_text, :] = (hidden[..., m_text, :] - mu_x) @ weight.T + mu_y
    if bool(is_vis.any()):
        if not has_vision(key):
            raise ValueError(
                "plato key 无 vision 分量（weight_vision），而 tags 含视觉行（tag==0）—— "
                "拒绝把视觉行静默走文本仿射投错；请用带参考图的语料重标 dual key")
        w_v = key[VISION_WEIGHT].to(device=hidden.device, dtype=hidden.dtype)
        if tuple(w_v.shape) != tuple(weight.shape):
            raise ValueError(
                f"plato vision 仿射形状 {tuple(w_v.shape)} != 文本仿射 {tuple(weight.shape)}"
                f"（两支必须同 d_source/d_target）")
        out[..., is_vis, :] = ((hidden[..., is_vis, :]
                                - key[VISION_MU_X].to(device=hidden.device, dtype=hidden.dtype))
                               @ w_v.T
                               + key[VISION_MU_Y].to(device=hidden.device, dtype=hidden.dtype))
    return out


def save_plato_key(path, weight, mu_x, mu_y, contrast=None, schema=SCHEMA_RIDGE,
                   dtype=torch.float32, extra_tensors=None, extra_metadata=None, vision=None):
    """写 key safetensors（Standard/Ridge schema）。contrast 是标定保真度（落 metadata 供追溯）。

    vision = (weight, mu_x, mu_y) 三元组 = 视觉支仿射，按标准名 `weight_vision / mu_x_vision /
    mu_y_vision` 落盘（tela / ComfyUI-PlatoKeys 互通）；None = 纯文本 key；残缺三元组显式拒。
    """
    from safetensors.torch import save_file

    tensors = {"weight": weight.to(dtype).contiguous(),
               "mu_x": mu_x.to(dtype).contiguous(),
               "mu_y": mu_y.to(dtype).contiguous()}
    if vision is not None:
        if len(vision) != 3:
            raise ValueError(f"plato vision 要 (weight, mu_x, mu_y) 三元组，收到 {len(vision)} 件")
        for t, name in zip(vision, (VISION_WEIGHT, VISION_MU_X, VISION_MU_Y)):
            tensors[name] = t.to(dtype).contiguous()
    for k, v in (extra_tensors or {}).items():
        tensors[k] = v.to(dtype).contiguous() if torch.is_tensor(v) else v
    metadata = {"plato.schema": schema}
    if contrast is not None:
        metadata["plato.contrast"] = str(contrast)
    for k, v in (extra_metadata or {}).items():
        metadata[k] = str(v)
    save_file(tensors, str(path), metadata=metadata)


def load_plato_key(path):
    """读 key safetensors -> {"schema", "weight", "mu_x", "mu_y", "contrast", ...}。

    schema 从 metadata `plato.schema` 认（缺省 ridge）；张量原样回（apply 时按 hidden dtype 升）。
    视觉支（`weight_vision / mu_x_vision / mu_y_vision`）在盘上就一并返回，`has_vision(key)` 认。
    """
    from safetensors import safe_open

    out = {}
    metadata = {}
    with safe_open(str(path), framework="pt") as f:
        metadata = dict(f.metadata() or {})
        for k in f.keys():
            out[k] = f.get_tensor(k)
    for required in ("weight", "mu_x", "mu_y"):
        if required not in out:
            raise ValueError(f"plato key {path} 缺必需张量 {required}（现有 {sorted(out)}）")
    schema = metadata.get("plato.schema", SCHEMA_RIDGE)
    contrast = metadata.get("plato.contrast")
    result = {"schema": schema, "metadata": metadata, "contrast": contrast}
    result.update(out)
    return result


def record_meta_path(value, root):
    """存侧记元数据路径：**可分发口径** —— 资产在模型根下记根相对路径（跨机器移植，装载侧
    按当前模型根解析），不在根下记绝对路径原样，本来就是相对的原样透传（相对 = 根相对，
    这是契约不是巧合）。root 由调用方注入（本模块不 import core，R3）。"""
    p = Path(str(value))
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.relative_to(Path(root)).as_posix()
    except ValueError:
        return str(p)


def resolve_meta_path(value, root):
    """装载侧解析元数据路径：相对 = 按模型根解析；绝对 = 原样。文件不在回 None
    （调用方显式拒、不猜不抄）；空串回 None。"""
    raw = str(value or "").strip()
    if not raw:
        return None
    p = Path(raw)
    cands = [Path(root) / p] if not p.is_absolute() else [p]
    for c in cands:
        if c.is_file():
            return c
    return None


def cosine_fidelity(projected, target):
    """标定保真度：逐 token 余弦相似度的均值（projected 与 target 同形 [..., d_target]）。

    这是"投影得像不像 target"的账（tela 报 0.999+ cosine）；落进 key metadata 供追溯。
    """
    p = projected.detach().float().cpu().reshape(-1, projected.shape[-1])
    t = target.detach().float().cpu().reshape(-1, target.shape[-1])
    if p.shape != t.shape:
        raise ValueError(f"cosine_fidelity 形状不齐：{tuple(p.shape)} vs {tuple(t.shape)}")
    pn = torch.nn.functional.normalize(p, dim=1)
    tn = torch.nn.functional.normalize(t, dim=1)
    return float((pn * tn).sum(dim=1).mean())