"""架构守卫（棘轮）：执法 docs/architecture.md §1 的 R1、R3–R8。

机制：每条守卫带一份 BASELINE（已登记的历史违规计数），断言「当前计数 == BASELINE」。
  - 新增违规 -> 红；
  - 修掉一处 -> 也红（要求同步删 BASELINE 条目）。
所以守卫从立宪第一天就有效，迁移只能前进不能后退。S4 收尾时 BASELINE 全部清零。

R2（engine 不得 import Comfy）由 tests/test_no_comfy_import.py 执法，不在本文件重复。
"""
import pathlib
import re
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "neolab"
CORE = SRC / "core"
FAMILIES = SRC / "families"

# 家族名 token：连字符/下划线变体一并覆盖（普查时引擎核心正是靠 `Qwen-Image` 这种写法漏掉的）。
# 不含 `tae` / `visual`：TAE 是技术名（Tiny AutoEncoder），在引擎里以**契约字段 `req.tae`、
# 能力位 `capabilities.tae_preview`、角色键 `"tae"`** 的身份出现，是通用词汇不是家族名。
FAMILY_TOKEN = re.compile(
    r"krea|qwen|q21|minimax|\bh3\b|moss|fl2va|ref2va|convrot|fp8_scaled|taeh3",
    re.IGNORECASE)
CORE_IMPORT = re.compile(r"^\s*(?:from|import)\s+neolab\.core")
PRIVATE_IMPORT = re.compile(r"from\s+(neolab[\w\.]*)\s+import\s+(?P<names>\([^)]*\)|[^\n#]+)")

# 守卫 3 白名单：这些测试的目的就是测家族内部实现，允许跨模块取私有名
PRIVATE_WHITELIST = {
    ("tests/test_engine_video.py", "_ref_layout"),
    ("tests/test_engine_video.py", "_ref_audio_rows"),
    # ensure 缝专测：`_ensure_asset` 就是被测对象本身（被逐出角色的重读口径）
    ("tests/test_engine_video.py", "_ensure_asset"),
    # Plato Keys 生产接线契约专测：donor 分支的 key 解析 / embeds 缓存身份 / tag 路由投影
    # 就是被测对象本身（与 test_model_minimaxh3_units 的驻留余量专测同一理由）
    ("tests/test_plato_wiring.py", "_resolve_plato_key"),
    ("tests/test_plato_wiring.py", "_te_fingerprint"),
    ("tests/test_plato_wiring.py", "_embeds_cache_path"),
    ("tests/test_plato_wiring.py", "_apply_plato"),
    # continuation 记录解析 / 路线校验专测（plan §10.4 Phase 2/3）：记录校验与
    # 链时钟接力就是被测对象本身（与 plato 接线专测同一理由）
    ("tests/test_continuation_pinning.py", "_resolve_continuation"),
    ("tests/test_continuation_pinning.py", "_check_continuation_route"),
    # 相干性件专测（plan §10.4 Phase 4）：首帧 / 人声捕获口径就是被测对象本身
    ("tests/test_coherence.py", "_first_frame_png_b64"),
    ("tests/test_coherence.py", "_voice_wav_b64"),
    ("tests/test_model_minimaxh3_units.py", "_inject_quant"),
    # 足迹感知驻留余量模型专测：margin 常量与推导函数就是被测对象本身
    ("tests/test_model_minimaxh3_units.py", "_DIT_NEVER_RESIDENT_MIB"),
    ("tests/test_model_minimaxh3_units.py", "_DIT_RESIDENT_HEADROOM_MIB"),
    ("tests/test_model_minimaxh3_units.py", "_h3_sampling_tokens"),
    ("tests/test_model_minimaxh3_units.py", "_h3_stream_margin"),
    ("tests/test_model_minimaxh3_units.py", "_h3_transient_mib"),
    # test_h3_dwd 是 dwd.py 内部公式专测（窗/全局注意力索引、rope/rotate 与
    # LakonLab 参照逐式对拍）——取私有名正是该测的目的
    ("tests/test_h3_dwd.py", "_global_rows"),
    ("tests/test_h3_dwd.py", "_rope"),
    ("tests/test_h3_dwd.py", "_rotate_"),
    ("tests/test_h3_dwd.py", "_window_rows"),
    # 批量逐发装配专测：_shot_request 就是被测对象本身（逐发首尾帧 / 种子取用与共享回落口径）
    ("tests/test_batch_video.py", "_shot_request"),
}

# ---- 基线（立宪时点实测，S1-S4 逐步清零）----
# R1：引擎核心写家族名。词表覆盖训练变体名与量化档名（fl2va/ref2va = H3 DiT 训练变体，
# convrot/fp8_scaled = 量化档名，taeh3 = 预览解码器名）——核心一旦按这些名字判分支，
# 就是家族知识漏进核心（家族自己认自己的权重，核心只记家族自报的变体）。
# P1-b/P1-c 已清零：video.py 的文件名变体嗅探改读家族自报的 assets["variant"]，
# schema.py 的能力位措辞去掉变体名，核心侧变体名/量化档名归零。
FAMILY_NAME_BASELINE = {}
# R3：下层 import neolab.core —— S1 已清零（EngineError 迁到 neolab/errors.py 后 lora_q21.py 解环）。
# families/ 是插件层：import core 的工具件（sampler/registry）合法，不在本守卫扫描面。
IMPORT_DIRECTION_BASELINE = {}
# R4：跨模块私有名 —— S4 已清零。挂载类在 S2 公开化（neolab/quant/mount.py），
# LoRA 内部件在 S4 公开化（parts/h3/lora.py 的 is_block_diag/split_qkv_lora/collect_entries，
# parts/q21/lora.py 的 pairs/attach_bypass，parts/krea2/dit.py 的 qt_fp8_from）。
PRIVATE_IMPORT_BASELINE = {}

# R5：根层平铺模块数 —— S4 已清零（21 个 shim 全部删除，业务模块全在包里）。
ROOT_FLAT_BASELINE = 0
# 永久叶子：宪法 §2 画在根层、S4 之后仍留在根层的模块，不计入平铺债
ROOT_FLAT_EXEMPT = {"errors.py"}

# R6：零件层/家族层自带资产绝对路径 —— 资产路径唯一真源是 core/registry.py
# （MODEL_ROOT + 角色 default + 请求 models 覆盖）。零件自带盘符路径 = 换机即坏，
# 且绕过 registry 的角色解析，Studio 侧看不见它用了哪个文件。
# 基线 = P0 立规时点实测（P4 逐文件迁进 registry 角色，每清一处往下调，清零后为空）。
ABS_PATH = re.compile(r'''["'][A-Za-z]:\\''')
ABS_PATH_BASELINE = {
    "src/neolab/parts/h3/te.py": 4,
    "src/neolab/parts/h3/sigmas.py": 3,
    "src/neolab/parts/krea2/dit.py": 3,
    "src/neolab/parts/h3/upscaler.py": 2,
    "src/neolab/parts/q21/dit.py": 2,
    "src/neolab/parts/q21/vae.py": 2,
    "src/neolab/parts/qwen3vl/te.py": 2,
    "src/neolab/parts/h3/tae.py": 1,
    "src/neolab/families/minimaxh3.py": 1,
}
# 豁免：core/registry.py 是唯一真源本体（默认值就是它该干的）；
# quant/model_index.py 的盘符是默认参数，调用方（registry）传 root 覆盖。
ABS_PATH_EXEMPT = {"src/neolab/core/registry.py", "src/neolab/quant/model_index.py"}

# R7：零件跨资产 import —— parts/<资产A> 不得 import parts/<资产B>。
# 零件之间共享的东西住在基座（quant/ media/ metrics/），不住在邻居零件里；
# 跨资产 import 会让"换掉 B 零件"连带炸掉 A，也让 A 的依赖表说谎。
# 基线 = P0 立规时点实测（P6 把共享件迁进基座后清零）。
CROSS_IMPORT = re.compile(r"from\s+neolab\.parts\.([A-Za-z0-9_]+)"
                          r"|from\s+\.\.([A-Za-z0-9_]+)")
CROSS_IMPORT_BASELINE: dict[tuple[str, str], int] = {
    ("src/neolab/parts/krea2/dit.py", "q21"): 1,     # 借 q21 的 is_sidecar
    ("src/neolab/parts/qwen3vl/te.py", "q21"): 1,    # 借 q21 的 is_sidecar
}

# R8：monorepo 隔离 —— src/neolab/** 不得 import / 引用 neostudio（Studio 包）。
# 引擎是下层、Studio 是上层消费者（方向同 R3，对象换成另一子树）：引擎不得知道桌面端存在。
# 判据大小写敏感钉的是**包名** `neostudio`（Python import 大小写敏感）；parts/h3/te.py
# 里那个 `NeoStudio-Minimal-1.6.0` 是第三方 ComfyUI 包目录（R6 基线在册），不是包引用，不误伤。
# `scripts/` `tools/` 是驱动脚本不是库，不在扫描面（startup_account.py 是驱动 harness）。
# 基线 = monorepo 合并时点（2026-12-07）实测：engine/src 零命中，新增即红。
NEOSTUDIO_BASELINE: dict[tuple[str, str], int] = {}


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def _rel(path):
    return path.relative_to(ROOT).as_posix()


def _fail(rule, baseline, current):
    """把实测值打成可直接粘贴回 BASELINE 的字面量，方便推进时同步。"""
    print(f"\n[{rule}] 当前实测 = {current!r}")
    print(f"[{rule}] 基线登记 = {baseline!r}")
    raise AssertionError(f"{rule} 违规计数与基线不符（新增违规则修代码；修掉违规则同步更新基线）")


def scan_family_names():
    """R1 实测：core/ 运行时里的家族名出现次数（家族声明住 families/，天然不在扫描面）。"""
    hits = Counter()
    for path in CORE.rglob("*.py"):
        rel = _rel(path)
        for line in _lines(path):
            match = FAMILY_TOKEN.search(line)
            if match:
                hits[(rel, match.group(0).lower())] += 1
    return hits


def scan_import_direction():
    """R3 实测：下层模块 import neolab.core 的次数（core/ 自身与 families/ 插件层除外）。"""
    hits = Counter()
    for path in SRC.rglob("*.py"):
        rel = _rel(path)
        if rel.startswith("src/neolab/core/") or rel.startswith("src/neolab/families/"):
            continue
        for line in _lines(path):
            if CORE_IMPORT.match(line):
                hits[rel] += 1
    return hits


def scan_private_imports():
    """R4 实测：跨模块 import 下划线私有名的次数（白名单除外）。"""
    hits = Counter()
    for path in list(SRC.rglob("*.py")) + list((ROOT / "tests").rglob("*.py")):
        rel = _rel(path)
        text = path.read_text(encoding="utf-8")
        for match in PRIVATE_IMPORT.finditer(text):
            names = match.group("names").strip().strip("()")
            for raw in names.split(","):
                name = raw.strip().split(" as ")[0].strip()
                if name.startswith("_") and name != "__all__":
                    if (rel, name) in PRIVATE_WHITELIST:
                        continue
                    hits[(rel, name)] += 1
    return hits


def scan_root_flat():
    """R5 实测：src/neolab 根层平铺的业务模块数（永久叶子除外）。"""
    return len([p for p in SRC.glob("*.py")
                if p.name != "__init__.py" and p.name not in ROOT_FLAT_EXEMPT])


def scan_abs_paths():
    """R6 实测：parts/ 与 families/ 里带盘符的资产路径字面量（按文件计数）。"""
    hits = Counter()
    targets = list((SRC / "parts").rglob("*.py")) + list(FAMILIES.rglob("*.py"))
    for path in targets:
        rel = _rel(path)
        if rel in ABS_PATH_EXEMPT:
            continue
        for line in _lines(path):
            if ABS_PATH.search(line):
                hits[rel] += 1
    return hits


def scan_cross_asset_imports():
    """R7 实测：parts/<资产A> import parts/<资产B> 的次数（A != B）。"""
    hits = Counter()
    for asset_dir in sorted(p for p in (SRC / "parts").iterdir() if p.is_dir()):
        for path in asset_dir.rglob("*.py"):
            rel = _rel(path)
            for line in _lines(path):
                match = CROSS_IMPORT.search(line)
                if not match:
                    continue
                target = match.group(1) or match.group(2)
                if target and target != asset_dir.name:
                    hits[(rel, target)] += 1
    return hits


def scan_neostudio_refs():
    """R8 实测：src/neolab 里 AST 级的 neostudio import + 字符串常量里的包名引用。"""
    import ast
    hits = Counter()
    for path in SRC.rglob("*.py"):
        rel = _rel(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "neostudio" or alias.name.startswith("neostudio."):
                        hits[(rel, alias.name)] += 1
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "neostudio" or mod.startswith("neostudio."):
                    hits[(rel, mod)] += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "neostudio" in node.value:
                    hits[(rel, "string")] += 1
    return hits


def test_family_names_stay_in_families():
    """R1：core/ 运行时不得出现家族名 —— 引擎不认具体家族（家族声明住 families/）。"""
    hits = scan_family_names()
    if hits != Counter(FAMILY_NAME_BASELINE):
        _fail("R1 家族名隔离", FAMILY_NAME_BASELINE, dict(hits))


def test_import_direction():
    """R3：下层（parts/quant/media/metrics 与根模块）不得 import neolab.core。"""
    hits = scan_import_direction()
    if hits != Counter(IMPORT_DIRECTION_BASELINE):
        _fail("R3 依赖方向", IMPORT_DIRECTION_BASELINE, dict(hits))


def test_no_private_imports_across_modules():
    """R4：跨模块不得 import 下划线私有名（公开 API 不该是私有的）。"""
    hits = scan_private_imports()
    if hits != Counter(PRIVATE_IMPORT_BASELINE):
        _fail("R4 私有名跨模块", PRIVATE_IMPORT_BASELINE, dict(hits))


def test_root_layer_has_no_flat_modules():
    """R5：src/neolab 根层不得平铺业务模块（永久叶子除外，见 ROOT_FLAT_EXEMPT）。"""
    flat = sorted(p.name for p in SRC.glob("*.py")
                  if p.name != "__init__.py" and p.name not in ROOT_FLAT_EXEMPT)
    assert len(flat) == ROOT_FLAT_BASELINE, (
        f"根层平铺 {len(flat)} 个模块，基线 {ROOT_FLAT_BASELINE}：{flat}")


def test_no_hardcoded_asset_paths():
    """R6：零件层/家族层不得自带盘符资产路径 —— 资产路径唯一真源是 core/registry.py。"""
    hits = scan_abs_paths()
    if hits != Counter(ABS_PATH_BASELINE):
        _fail("R6 资产路径唯一真源", ABS_PATH_BASELINE, dict(hits))


def test_parts_do_not_import_each_other():
    """R7：零件不得跨资产 import —— 零件间共享的东西住基座（quant/media/metrics）。"""
    hits = scan_cross_asset_imports()
    if hits != Counter(CROSS_IMPORT_BASELINE):
        _fail("R7 零件跨资产 import", CROSS_IMPORT_BASELINE, dict(hits))


def test_engine_src_never_references_studio():
    """R8：src/neolab 不得 import / 引用 neostudio —— 引擎是下层，不得知道桌面端存在。"""
    hits = scan_neostudio_refs()
    if hits != Counter(NEOSTUDIO_BASELINE):
        _fail("R8 monorepo 隔离（引擎不引用 Studio）", NEOSTUDIO_BASELINE, dict(hits))
