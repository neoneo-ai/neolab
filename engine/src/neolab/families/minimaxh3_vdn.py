"""VDN-H3 stage-dmd 补丁的请求面（契约常量 + 配对校验 + 挂载/卸载/发布钩子）。

从家族主文件 `minimaxh3.py` 拆出（2026-12-09 用户指示：家族文件里插件专属代码偏多）——
VDN 补丁的请求面规则全住本模块；家族主文件只做三件事：import 接线（FamilySpec 钩子 /
SamplingSpec 契约档）、把配对校验委托给 `check_request_surface`、在 `prepare_streams`
里调 `vdn_publish` 发布逐请求几何。

为什么不住 `parts/h3/vdn.py`：parts 层被 R3 守卫禁 import `neolab.core`
（`registry.resolve_model` 是配对校验的依赖），而家族知识（变体判定 `variant_of`、
roles 表的 dit 默认名）也不该向下流——请求面住家族层、机制住零件层
（`parts/h3/vdn.py`），本模块是两者之间唯一的桥。家族知识由家族文件注入
（`dit_default` / `variant_of` 参数），本模块不反向 import 家族主文件（零环）。
"""
from pathlib import Path

from neolab.errors import EngineError
from neolab.parts.h3 import vdn as vdn_parts

# VDN-H3 stage-dmd 运行时补丁的采样契约（插件示例工作流实提：er_sde + beta(0.6/0.6) +
# 8 步 + 出厂 shift 12/3；r0-survey §3.1）。er_sde/beta 只对带 vdn_stage 的请求成立
# （与 pi_flow 的「少步格对基座模型没有依据」同纪律）；裸用 = 显式拒。
VDN_SAMPLER = "er_sde"
VDN_SCHEDULER = "beta"
VDN_STEPS = (8,)

# assets 存放点（家族 `_dwd_refiner` 同款纪律：apply 写、release 清、prepare_streams 读）
_VDN_STATE_KEY = "_vdn_state"


def check_request_surface(req, v, models, *, dit_default, variant_of):
    """VDN 契约面 + 配对校验（VDN 补丁的全部请求面规则；家族 `validate_request` 只委托）。

    纪律（全部显式 EngineError，不静默降级；r0-survey §3.3）：
      1. 裸 er_sde/beta（无 vdn_stage）= 验收面外显式拒（与 pi_flow 同纪律）；
      2. 互斥：pi-H3 adapter（两者都动 adaln/权重路径，叠加未验收）/ 社区 LoRA
         （turbo adapter 替代而非叠加社区 turbo LoRA——插件 README 原文，v1 从严）；
      3. 契约面：er_sde + beta + steps ∈ VDN_STEPS + 出厂 shift（蒸馏轨迹只在这张
         格上校准，pi-H3 同纪律）；
      4. v1 验收面 = t2va 风格：全参考（refs）/ 首尾帧锚点 / ref2va 变体都拒
         （VDN 训练只覆盖 t2va 风格布局；锚点+VDN 质量 = R4 用户目检）；
      5. 工件存在预检（目录级 stat，零载权重）：pruned dit → curve 件必需（标准
         turbo 的 adaln 入维 2688 与 pruned rank-8 不合，r0-survey §2.4）；标准 dit
         → turbo 件必需。深度配对（branch 键集/形状/表锚/逆向对账）在
         `load_vdn_stage`（阶段一）——这里只做「不白装权重」的早失败面。

    家族知识由家族文件注入：`dit_default`（roles 表的 dit 默认名——请求未显式给
    dit 时的回落）、`variant_of`（变体判定——家族专属知识，零件层不做）。
    """
    from neolab.core import registry
    from neolab.parts.h3.pruned import is_pruned_header
    from neolab.quant.header import read_header

    vdn = str(models.get("vdn_stage") or "").strip()
    adapter = str(models.get("adapter") or "").strip()
    if req.sampler == VDN_SAMPLER and not vdn:
        raise EngineError(
            "vdn_pairing_violation",
            f"{VDN_SAMPLER} kernel 只在 --model vdn_stage=<stage 目录> 下成立"
            f"（VDN 8 步契约面）——裸用是验收面外，基座请用 sampler=euler")
    if req.scheduler == VDN_SCHEDULER and not vdn:
        raise EngineError(
            "vdn_pairing_violation",
            f"{VDN_SCHEDULER} scheduler 只在 --model vdn_stage=<stage 目录> 下成立"
            f"（VDN 8 步契约面）——裸用是验收面外，基座请用 scheduler=simple")
    if not vdn:
        return
    if adapter:
        raise EngineError(
            "vdn_pairing_violation",
            "vdn_stage 与 pi-H3 adapter 互斥——两者都动 adaln/权重路径，叠加未验收；"
            "请二选一（VDN 8 步契约：--model vdn_stage=<目录> --sampler er_sde "
            "--scheduler beta --steps 8）")
    if list(req.lora or []):
        raise EngineError(
            "vdn_pairing_violation",
            "vdn_stage 与 LoRA 互斥——turbo adapter 替代而非叠加社区 turbo LoRA"
            "（插件 README 原文），v1 从严；请去掉 --lora 再试")
    if req.sampler != VDN_SAMPLER:
        raise EngineError(
            "vdn_pairing_violation",
            f"VDN 8 步契约要求 sampler={VDN_SAMPLER}（收到 {req.sampler!r}）——"
            f"加 --sampler {VDN_SAMPLER}")
    if req.scheduler != VDN_SCHEDULER:
        raise EngineError(
            "vdn_pairing_violation",
            f"VDN 8 步契约要求 scheduler={VDN_SCHEDULER}（收到 {req.scheduler!r}）——"
            f"加 --scheduler {VDN_SCHEDULER}（步数只收 {list(VDN_STEPS)}）")
    if int(req.steps) not in VDN_STEPS:
        raise EngineError(
            "vdn_pairing_violation",
            f"VDN turbo 契约只收 steps={list(VDN_STEPS)}（收到 {req.steps}）——"
            f"蒸馏轨迹只在 8 步档校准，其它步数 = 口径外产物")
    if req.shift is not None and float(req.shift) != float(v.get("shift", 12.0)):
        raise EngineError(
            "vdn_pairing_violation",
            f"VDN 在出厂 shift={v.get('shift')} 的格上蒸馏，收到 --shift {req.shift}")
    if any((v.get("refs") or {}).values()):
        raise EngineError(
            "vdn_pairing_violation",
            "VDN 训练只覆盖 t2va 风格布局，全参考不在 v1 验收面（R4 用户目检）——"
            "请用不带 vdn_stage 的基座跑参考")
    if v.get("anchors"):
        raise EngineError(
            "vdn_pairing_violation",
            f"首尾帧锚点 + VDN 不在 v1 验收面（VDN 训练只覆盖 t2va 风格布局；"
            f"锚点质量 = R4 用户目检），收到 {list(v['anchors'])}")
    # dit 变体 + 工件存在预检（header 级 / 目录级，零载权重）
    dit_name = str(models.get("dit") or "").strip() or dit_default
    try:
        dit_path = registry.resolve_model("dit", dit_name)
        header = read_header(str(dit_path))
    except EngineError:
        return                      # 解析失败由 resolve_models 稍后显式报，这里不抢跑
    try:
        stage_path = Path(str(registry.resolve_model("vdn_stage", vdn)))
    except EngineError:
        return                      # 同上：resolve_models 稍后报
    if variant_of(dit_path) == "ref2va":
        raise EngineError(
            "vdn_pairing_violation",
            "ref2va 变体 + VDN 不在 v1 验收面（VDN 训练只覆盖 t2va 风格布局）——"
            "请用 fl2va 权重")
    pruned = is_pruned_header(header)
    need = vdn_parts.CURVE_ADAPTER_DIR if pruned else "turbo"
    for rel in ("model_spec.json", "linear_branch/model.safetensors",
                "adapters/default", f"adapters/{need}"):
        if not (stage_path / rel).exists():
            hint = ("pruned 配对需要 curve 件（标准 turbo 的 adaln 入维 2688 与 "
                    "pruned rank-8 不合，r0-survey §2.4）" if pruned else
                    "stage 目录不完整——保持官方发布目录结构原样")
            raise EngineError(
                "vdn_pairing_violation",
                f"VDN stage 缺 {rel}——{hint}",
                details={"stage": str(stage_path), "missing": rel})


def apply_vdn(assets, vdn_path, device, dtype):
    """VDN-H3 stage-dmd 补丁挂载（采样前挂，核心 finally 卸——与 adapter 同生命周期）。

    阶段一 `load_vdn_stage`（mtime 戳缓存：全量校验 + pruned curve 逆向，零模型改动）
    + 阶段二 `attach_vdn`（VDN processor × 块 + 惰性 merge 钩子；权重从未被持久改动
    ——构造性零残留）。键集/形状/表锚/配对全在 `parts/h3/vdn.py` 仲裁；采样契约与
    基座变体配对在 `check_request_surface`，装载前就拒。state 挂
    `assets["_vdn_state"]`（`vdn_publish` 发布逐请求几何；`_dwd_refiner` 同款存放
    纪律，release 清）。`dtype` 不在这里消费：merge 常驻 = 盘上 dtype（BF16），
    激活 dtype 运行期跟随。
    """
    model = assets.get("dit")
    if not model or not vdn_path:
        return {"stats": vdn_stats_empty(), "state": None}
    stage = vdn_parts.load_vdn_stage_cached(str(vdn_path), model)
    state, stats = vdn_parts.attach_vdn(model, stage, device=device)
    assets[_VDN_STATE_KEY] = state
    return {"stats": stats, "state": state}


def release_vdn(assets, vdn_state, device, dtype):
    """卸处理器/钩子 + 扫描还原本就未动的权重 + 清 vendor 缓存（会话复用零残留）。"""
    model = assets.get("dit")
    assets.pop(_VDN_STATE_KEY, None)
    if not model:
        return 0
    return vdn_parts.release_vdn(model, (vdn_state or {}).get("state"))


def vdn_publish(assets, cond):
    """`prepare_streams` 的委托点：逐请求几何在采样前发布（没挂 vdn_stage = no-op，
    零接触）。规则住本模块——家族主文件不出现 VDN 存放键与几何派生。"""
    state = assets.get(_VDN_STATE_KEY)
    if state is not None:
        vdn_parts.publish_layout(state, cond)


def vdn_stats_empty():
    """无 stage 请求的空账（`PluginSpec.stats_empty` 同一本——没挂该插件的请求
    账本页显式 0，不藏状态；键形 = `apply_vdn` 返回的 stats）。"""
    return {"stage": "", "branch_blocks": 0, "adapters": {}, "merge_targets": 0,
            "adapter_resident_bytes": 0, "pruned": False, "bias_deltas": 0,
            "processors": 0}
