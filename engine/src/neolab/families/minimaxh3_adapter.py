"""pi-H3 蒸馏 adapter 的请求面（契约常量 + 配对校验 + 挂载/卸载钩子 + DWD refiner 存放）。

从家族主文件 `minimaxh3.py` 拆出（2026-12-09 用户指示：家族文件里插件专属代码偏多，
与 `minimaxh3_vdn.py` 同模式）——蒸馏 adapter 的请求面规则全住本模块；家族主文件只做
import 接线（FamilySpec 钩子 / SamplingSpec 契约档）、把配对校验委托给
`check_adapter_request`、在 `prepare_streams`/`decode_video` 走
`clear_stale_dwd_refiner`/`take_dwd_refiner` 管理 DWD refiner 存放。

为什么不住 `parts/h3/adapter.py`：parts 层被 R3 守卫禁 import `neolab.core`
（`registry.resolve_model` 是配对校验的依赖），而家族知识（变体判定 `variant_of`、
roles 表的 dit 默认名）也不该向下流——请求面住家族层、机制住零件层（键集/形状/
两阶段/前向旁路/DWD 建模块），本模块是两者之间唯一的桥。家族知识由家族文件注入
（`dit_default` / `variant_of` 参数），本模块不反向 import 家族主文件（零环）。
"""
from pathlib import Path

from neolab.errors import EngineError
from neolab.parts.h3.adapter import load_adapter, release_adapter

# pi-Flow 少步调度名：核心按 req.scheduler 透传，表形住家族声明（SamplingSpec.sigmas_by_scheduler）
PI_FLOW = "pi_flow"
# pi-H3 1.5 adapter 只验过的蒸馏步数（卡片口径 2/4 步）；其它步数 = 蒸馏轨迹外推，显式拒
PI_FLOW_STEPS = (2, 4)

# DWD refiner 存放点（release_adapters 写、decode_video pop 即弃、prepare_streams 清
# 上一发残留——三点共用一键，存放约定只住本模块）
_DWD_REFINER_KEY = "_dwd_refiner"


def adapter_stats_empty():
    """无 adapter 请求的空账（`PluginSpec.stats_empty` 同一本——没挂该插件的请求
    账本页显式 0，不藏状态；键形 = `apply_adapters` 返回的 stats）。"""
    return {"file": "", "lora": 0, "overrides": 0, "scale": 1.0}


def check_adapter_request(req, v, models, *, dit_default, variant_of):
    """pi-H3 蒸馏 adapter 的配对校验（全部请求面规则；家族 `validate_request` 只委托）。

    配对纪律（全部显式 EngineError，不静默降级）：
      1. `pi_flow` 调度只在带 adapter 时成立（少步格对基座模型没有依据）；带 adapter：
         scheduler 必须 pi_flow、steps ∈ PI_FLOW_STEPS、shift 必须出厂档（adapter 在这张
         格上蒸馏，换格 = 口径外）；
      2. 全参考输入（refs）拒——adapter 只训了文本/首帧/尾帧条件面；
      3. D7：DWD 变体（像素精修替代解码路径）与 upscale/tae 不兼容——变体判定只读
         文件头（零载权重）；仅在请求了 upscale/tae 时才查（phase1 adapter 不误伤）；
      4. 基座必须 pruned 档（header 事实：adaln_t_table 查表 + AdaLN 入维 == 表秩）——
         标准骨架 = adapter_base_not_pruned（早失败：不等 TE/DiT 装完）；
      5. ref2va 变体拒——adapter 只训了 fl2va 条件面。

    家族知识由家族文件注入：`dit_default`（roles 表的 dit 默认名——请求未显式给
    dit 时的回落）、`variant_of`（变体判定——家族专属知识，零件层不做）。
    """
    from neolab.core import registry
    from neolab.parts.h3.pruned import is_pruned_header
    from neolab.quant.header import read_header

    adapter = str(models.get("adapter") or "").strip()
    if req.scheduler == PI_FLOW and not adapter:
        raise EngineError(
            "request_invalid",
            f"{PI_FLOW} 调度只在蒸馏 adapter 下成立（少步 sigma 表对基座模型没有依据）——"
            f"带 --model adapter=<pi-H3 文件> 再用这个调度，或回 scheduler=simple")
    if not adapter:
        return
    if req.scheduler != PI_FLOW:
        raise EngineError(
            "request_invalid",
            f"蒸馏 adapter 只在 {PI_FLOW} 调度下成立（收到 scheduler={req.scheduler!r}）——"
            f"加 --scheduler {PI_FLOW}（步数只收 {list(PI_FLOW_STEPS)}）")
    if int(req.steps) not in PI_FLOW_STEPS:
        raise EngineError(
            "request_invalid",
            f"pi-H3 adapter 只收 steps={list(PI_FLOW_STEPS)}（收到 {req.steps}）——"
            f"蒸馏轨迹只在这两档校准，其它步数 = 口径外产物")
    if req.shift is not None and float(req.shift) != float(v.get("shift", 12.0)):
        raise EngineError(
            "request_invalid",
            f"adapter 在出厂 shift={v.get('shift')} 的格上蒸馏，收到 --shift {req.shift}")
    used_refs = [k for k in ("ref_images", "ref_videos", "ref_audios")
                 if list(getattr(req, k, None) or [])]
    if used_refs:
        raise EngineError(
            "request_invalid",
            f"pi-H3 adapter 只训了文本/首帧/尾帧条件面，全参考（{'+'.join(used_refs)}）"
            f"不在验收范围——请用不带 adapter 的基座（scheduler=simple）跑参考")
    # D7：DWD 变体（像素精修替代解码路径）与 upscale/tae 不兼容——变体判定只读
    # 文件头（零载权重）；仅在请求了 upscale/tae 时才查（phase1 adapter 不误伤）
    if float(req.upscale) > 0 or bool(req.tae):
        is_dwd = False
        try:
            from safetensors import safe_open

            from neolab.parts.h3.adapter import adapter_variant
            adapter_path = registry.resolve_model("adapter", adapter)
            with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
                is_dwd = adapter_variant(list(f.keys())) == "dwd"
        except EngineError:
            pass                      # 解析失败由 resolve_models 稍后显式报，这里不抢跑
        if is_dwd:
            what = "upscale>0" if float(req.upscale) > 0 else "tae=True"
            raise EngineError(
                "request_invalid",
                f"DWD 像素精修 adapter 替代 VAE 解码路径，与 {what} 不兼容（D7）——"
                f"DWD 出片请去掉该项；要 upscale/tae 请用基座权重"
                f"（scheduler=simple、不带 adapter）")
    # 基座架构档 + 变体（header 级 / 文件名级，零载权重）
    dit_name = str(models.get("dit") or "").strip() or dit_default
    try:
        dit_path = registry.resolve_model("dit", dit_name)
        header = read_header(str(dit_path))
    except EngineError:
        return                      # 解析失败由 resolve_models 稍后显式报，这里不抢跑
    if not is_pruned_header(header):
        raise EngineError(
            "adapter_base_not_pruned",
            f"{Path(str(dit_path)).name} 是标准骨架（无 adaln_t_table 查表，或 adaln 入维 ≠ 表秩）"
            f"—— pi-H3 adapter 只配 pruned 档权重（minimax_h3_*_pruned_int8_convrot 一类）；"
            f"显式 --model dit=<pruned 文件> 再试")
    if variant_of(dit_path) == "ref2va":
        raise EngineError(
            "request_invalid",
            "pi-H3 adapter 只训了文本/首帧/尾帧条件面，ref2va（全参考）变体不在验收范围——"
            "请用 fl2va pruned 件")


def apply_adapters(assets, adapter_path, device, dtype):
    """pi-H3 蒸馏 adapter 挂载（P2 生命周期与 LoRA 同：采样前挂，核心 finally 卸）。

    adapter = rank-64 LoRA（前向旁路：基座 GEMM 逐位不变）+ 整权重覆盖（可还原 state 表）；
    DWD 变体另挂像素精修器（`dwd_norm_out` 上卡 / refiner 留 CPU）+ norm_out 捕获钩子。
    键集/形状/格式全在 `parts/h3/adapter.py` 仲裁（两阶段：先全量校验后改动，
    失败 = 显式 EngineError 且模型零改动）。配对校验（pruned 基座 / 步数 / 调度 /
    D7 upscale·tae）在 `check_adapter_request`，装载前就拒。`dtype` = DWD 新建模块与
    QT 覆盖的 dtype（bf16 档）。
    """
    model = assets.get("dit")
    if not model or not adapter_path:
        return {"stats": adapter_stats_empty(), "state": []}
    state = []
    stats = load_adapter(str(adapter_path), model, device=device, state=state, scale=1.0,
                         dtype=dtype)
    return {"stats": stats, "state": state}


def release_adapters(assets, state, device, dtype):
    """卸前向旁路 + 回滚整权重覆盖（会话复用：下一发请求回到基座权重）。

    DWD 变体：refiner 只有解码阶段要用，而采样阶段 finally 先卸 adapter（pipeline.py:199）
    ——从模型摘下暂存进 assets（`take_dwd_refiner` 消费、用完即弃 = 零残留）；
    `dwd_norm_out` 采样完不再需要，一并摘下丢掉。`release_adapter` 的 dwd_module
    条目因预 pop 而空操作，其余还原（旁路 / 覆盖 / QT 快照 / 捕获钩子 / 捕获位）照常。
    """
    model = assets.get("dit")
    if not model:
        return 0
    entries = (state or {}).get("state", [])
    if any(item.get("kind") == "dwd_module" for item in entries):
        refiner = model._modules.pop("dwd_pixel_refiner", None)
        model._modules.pop("dwd_norm_out", None)
        if refiner is not None:
            assets[_DWD_REFINER_KEY] = refiner
    return release_adapter(model, entries)


def take_dwd_refiner(assets):
    """`decode_video` 的消费点：pop 即弃（零残留）；没挂 DWD = None。"""
    return assets.pop(_DWD_REFINER_KEY, None)


def clear_stale_dwd_refiner(assets):
    """`prepare_streams` 的残留清理点（会话复用：这一发不是 DWD = 不得有残留）。"""
    assets.pop(_DWD_REFINER_KEY, None)
