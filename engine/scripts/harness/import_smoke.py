"""Tier B 冒烟：import 图 + 家族注册 + manifest + 契约，全程零显存。

搬迁期间每步必跑（Tier A 全量 pytest 之外的第二道门）。它验的是搬迁的真实风险面：
import 路径是否断、shim 是否生效、家族注册是否还跑得起来、契约是否还校验得动。
**不加载任何模型文件、不初始化 CUDA。**

用法：python scripts/harness/import_smoke.py
"""
import importlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

LORA_SAMPLE = ("F:/comfy/Comfyui-WF-2026.8.8/ComfyUI/loras/"
               "qwen-image-2.1-outpaint-v2.safetensors")


def module_names():
    """src/neolab 下全部模块（含包本身），按 import 依赖顺序（浅->深）排序。"""
    names = []
    for p in sorted((ROOT / "src" / "neolab").rglob("*.py")):
        parts = list(p.relative_to(ROOT / "src").parts)
        parts[-1] = parts[-1][:-3]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            continue
        names.append(".".join(parts))
    return sorted(names, key=lambda n: (n.count("."), n))


def main():
    import torch
    failed, imported = [], []
    cuda_init_by = None
    for name in module_names():
        try:
            importlib.import_module(name)
            imported.append(name)
        except Exception as exc:
            failed.append((name, f"{type(exc).__name__}: {exc}"))
        if cuda_init_by is None and torch.cuda.is_initialized():
            cuda_init_by = name   # 报告：import 顺序敏感（engine/__init__.py 的 alloc 环境变量要在 CUDA 之前）

    # 家族注册：import 即注册，取不到就是 families/__init__.py 断了
    # id 从注册表动态取（不硬编码：加家族不用改这个冒烟）
    import neolab.engine.families as fam
    assert fam.FAMILIES, "家族注册表为空：families/__init__.py 的 import 即注册断了"
    registry = {n: fam.get_family(n) for n in sorted(fam.FAMILIES)}
    for name, spec in registry.items():
        assert spec is not None, f"家族未注册：{name}"
        assert spec.roles, f"家族声明缺 roles：{name}"

    # manifest：家族 × 能力矩阵 × 契约字段（Neo-Studio 技能开关的数据源）
    from neolab.engine.manifest import manifest
    man = manifest()
    assert man["families"], "manifest 没探测到任何家族"

    # 契约：LoRA 正例 + 已删字段负例 + 越界负例（validate 失败口径是抛 EngineError）
    from neolab.engine.families import get_family
    from neolab.engine.families.base import EngineError
    from neolab.engine.schema import GenerateRequest, validate

    spec = get_family("qwen21")
    base = dict(family="qwen21", prompt="x", width=1024, height=576)
    v = validate(GenerateRequest(**base, lora=[{"path": LORA_SAMPLE, "strength": 0.8}]), spec)
    assert v, "LoRA 契约正例被拒"
    try:
        validate(GenerateRequest(**base, lora=[{"path": LORA_SAMPLE, "strength": 9.0}]), spec)
        raise AssertionError("strength 越界应被拒")
    except EngineError:
        pass
    try:
        GenerateRequest(family="qwen21", prompt="x", mode="face_swap")
        raise AssertionError("mode 字段应已从契约删除（引擎不枚举模式）")
    except TypeError:
        pass

    # 零显存：允许 CUDA 上下文被拉起（is_available() 就会初始化），但显存上不得有任何张量
    allocated = torch.cuda.memory_allocated() if torch.cuda.is_initialized() else 0

    print(f"模块 import：{len(imported)} 个成功，{len(failed)} 个失败")
    for name, err in failed:
        print(f"  FAIL {name}: {err}")
    print(f"家族注册：{sorted(registry)}")
    print(f"manifest：{len(man['families'])} 家族 / 能力矩阵 {len(man['capabilities'])} 项 / "
          f"契约字段 {len(man['request_fields'])} 个 / 内核 {sorted(man['kernels'])}")
    print("契约：LoRA 正例通过 / mode 字段已删 / strength 越界被拒")
    print(f"CUDA 上下文：{'由 ' + cuda_init_by + ' 触发初始化' if cuda_init_by else '未初始化'}"
          f"（torch {torch.__version__}）")
    print(f"显存张量：{allocated} bytes（应为 0 —— 冒烟不得加载模型）")
    assert allocated == 0, f"冒烟在显存上留下 {allocated} bytes，说明有模块 import 时加载了模型"
    if failed:
        print("\nTIER B FAIL")
        return 1
    print("\nTIER B PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
