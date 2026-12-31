"""模型注册表（M6-P0）：相对名 -> 绝对路径、header 签名认家族、找不到就显式报错。

核心侧不认家族名：家族识别走 `families.base.detect_family`（插件自己声明根键签名），
LoRA 的识别走家族自声明的 `lora_detect` 签名（`lora_family`，LoRA 文件没有基模键），
蒸馏 adapter 的识别走 `adapter_detect` 签名（`adapter_family`，与 loras/ 目录的 LoRA 键形
互斥；LoRA 签名零命中再判 adapter，命中即把清单行 role 改标成 `adapter`），
TE / VAE 的识别走 `te_detect` / `vae_detect` 形状签名（`te_family` / `vae_family`；
条件件在解析期真执法：`component_family_mismatch`）。
`list_models` 把 header 签名结果缓存在 `FAMILY_CACHE`（默认 `reports/engine_model_families.json`，
落点由 `NEO_ENGINE_CACHE` 整份换走 —— 桌面端把它指到 `<数据根>/cache/`；
条件件 / adapter 条目用 `te:` / `vae:` / `adapter:` / `adapter_variant:` 命名空间，
与基模/LoRA 同表不串），
供 Neo-Studio 的 `/engine/models` 与能力矩阵用。缓存里的 `unsupported(...)` 是**可重判的**
（读侧只吃正判定，见 `_cached_positive`）：负判定只代表"当时那份家族清单认不出"，
新家族落地后必须认得回来 —— 清缓存不是必需品。
"""
import hashlib
import json
import os
import threading
from pathlib import Path

from neolab.families.base import FAMILIES, detect_family
from neolab.errors import EngineError
from neolab.quant.model_index import scan
from neolab.quant.sidecar import is_sidecar   # 通用量化附属键判定（不再借道家族键映射件）
from neolab.quant.header import (FORM_QUANT, detect_quant_form, detect_quant_forms, int4_packed_keys,
                                 logical_weight_shape, read_header, strip_model_prefix)

# 模型根的可移植缺省（2026-12-29 立）：缺省 = 字面 `<仓库根>/models`（派生、自动建），
# 全程不特判任何盘符 —— 用户模型在别处（含旧机器位）属用户自行配置的事，代码不认知。
# 覆盖链（高优先在前）：显式 `--model-root`（`set_model_root`）> env `NEO_MODEL_ROOT`
# >（桌面端）设置键 `model_root`（宿主 `applyEngineEnv` 搬进 env）> 派生缺省。
def _find_repo_root(start=None):
    """marker 上溯仓库根：从 `start`（缺省 = 本文件）上找含 `.git` 的祖先。

    不写死层数（`parents[N]` 那种）：开发形态、worktree、安装形态各走各的锚点。
    找不到 = 打包 / wheel 形态（不在仓库里跑），给 None，由调用侧落文档化缺省。
    """
    p = Path(start).resolve() if start is not None else Path(__file__).resolve()
    for cand in (p, *p.parents):
        if (cand / ".git").exists():
            return cand
    return None


def resolve_model_root(env=None, base=None) -> Path:
    """模型根解析（唯一真源）：env 非空用它（不 mkdir）；否则派生 `<base>/models` 并自动建。

    - env 非空 = 用户显式指向（env `NEO_MODEL_ROOT` 或更上层搬进来的值）：原样用，
      **不 mkdir** —— 用户指到别的库，不替他建目录；
    - 派生缺省 = `base/"models"`；`base` 缺省 = marker 上溯仓库根（`_find_repo_root`）；
    - marker 找不到（打包 / wheel 形态）= 回落进程 CWD（文档化缺省，不猜盘符）；
    - **仅派生缺省** `mkdir(parents=True, exist_ok=True)`：新机器开箱即用，目录跟着仓库走。
    """
    value = env if env is not None else os.environ.get("NEO_MODEL_ROOT", "")
    if str(value).strip():
        return Path(str(value).strip())
    root = Path(base) if base is not None else _find_repo_root()
    if root is None:
        root = Path.cwd()
    default = Path(root) / "models"
    default.mkdir(parents=True, exist_ok=True)
    return default


def model_root_source():
    """当前生效根的出处（`env` / `param` / `default`）：健康面与设置页要看得见默认兜底。"""
    return MODEL_ROOT_SOURCE


MODEL_ROOT_SOURCE = "env" if str(os.environ.get("NEO_MODEL_ROOT", "")).strip() else "default"
MODEL_ROOT = resolve_model_root()


def set_model_root(path):
    """显式覆盖入口（CLI `--model-root` 参数的落点）：根与出处一起换。

    消费侧（`resolve_model` / `list_models` / `acquire.plan_family`）都在**调用期**读
    `MODEL_ROOT`，改完即生效 —— import 期读一次只约束缺省链（env / 派生）。
    """
    global MODEL_ROOT, MODEL_ROOT_SOURCE
    MODEL_ROOT = Path(str(path).strip())
    MODEL_ROOT_SOURCE = "param"

ROLE_DIRS = {
    "dit": ["diffusion_models"],
    "te": ["text_encoders"],
    "vae": ["vae", "vae_approx"],
    "tae": ["vae_approx"],
    "lora": ["loras"],
    # 蒸馏 adapter（pi-Flow 一类：LoRA + 整权重覆盖，配对校验在家族侧）与 LoRA 同目录
    "adapter": ["loras"],
    # 视频角色（M7）：视频/音频 VAE 与 latent upscaler 都在 vae 目录下
    "video_vae": ["vae", "vae_approx"],
    "audio_vae": ["vae"],
    "upscaler": ["latent_upscale_models", "vae", "upscale_models"],
    # stage-dmd 运行时补丁（目录角色：解析对象是官方发布目录结构
    # model_spec.json + linear_branch/ + adapters/，角色名住家族声明 plugins 表 / roles 表）
    "vdn_stage": ["vdn"],
    # 条件塔 tokenizer（文件角色：解析对象是自足词表文件，如 `tokenizer.json`；与 dit/te/vae
    # 同一条可移植链——经 registry 从模型根解析，不靠 env / 写死盘符路径）
    "tokenizer": ["tokenizers"],
}
# 目录角色：解析目标是**目录**不是权重文件——resolve_model 对这些角色收 is_dir
# （stage 目录 = 官方发布整目录原样落模型根；目录名即候选，不做 rglob 递归）。
DIR_ROLES = {"vdn_stage"}
# model_index 的角色名 -> 引擎角色名
INDEX_ROLE = {"dit": "dit", "te": "te", "text_encoder": "te", "vae": "vae",
              "tae": "tae", "lora": "lora", "controlnet": "controlnet",
              "upscaler": "upscaler", "audio_vae": "audio_vae", "video_vae": "video_vae",
              "gguf": "llm"}
# 签名缓存的落点与模型根同一口径（桌面端「一个数据目录装下一切」：Neo-Studio 在 import 引擎
# 之前把 `NEO_ENGINE_CACHE` 写成 `<数据根>/cache/engine_model_families.json`，换数据目录 =
# 缓存跟着走，不再散成「CWD / 安装目录 / 引擎仓库」三份）。不设环境变量时照旧 = 进程 CWD 下
# 那份相对路径，与引擎既有冒烟脚本逐位一致。
FAMILY_CACHE = Path(os.environ.get("NEO_ENGINE_CACHE") or "reports/engine_model_families.json")


def header_shapes(path):
    """header 里的权重键 -> 形状（去 __metadata__ 与量化附属键，前缀归一）。

    ComfyUI repack 把整副键挂在 `model.diffusion_model.` 前缀下，家族签名与装载层按裸键
    建模 —— 在这里剥前缀（只在整副同前缀时剥，见 `quant/header.py:strip_model_prefix`）：
    真机 17 发前缀 repack 剥完与已验裸键文件逐键相等。

    `.gguf` 容器没有 safetensors header：张量表就是事实（`quant/gguf.py:gguf_shapes`，
    形状已是 torch 序），社区导出是裸键，前缀归一照走（有前缀的写者也不撞）。
    """
    if str(path).lower().endswith(".gguf"):
        from neolab.quant.gguf import gguf_shapes
        shapes = dict(gguf_shapes(path))
        _, prefix = strip_model_prefix(shapes.keys())
        return shapes if not prefix else {k[len(prefix):]: v for k, v in shapes.items()}
    header = read_header(Path(path))
    packed = int4_packed_keys(path, header)
    shapes = {k: logical_weight_shape(header, k, packed) for k in header
              if k != "__metadata__" and not is_sidecar(k)}
    _, prefix = strip_model_prefix(shapes.keys())
    if not prefix:
        return shapes
    return {k[len(prefix):]: v for k, v in shapes.items()}


def weight_keys(path):
    return set(header_shapes(path))


_quant_form_cache = {}
_quant_forms_cache = {}


def quant_form_of(path, cache=True):
    """header 量化形态（`quant/header.py:detect_quant_form`），进程内缓存；读不了 header 给空串。

    给 Studio/前端的「这发文件到底是什么码制」用 —— 文件名那串标记是 hint，不是事实。
    """
    key = str(Path(path))
    if cache and key in _quant_form_cache:
        return _quant_form_cache[key]
    try:
        form = detect_quant_form(key)
    except (EngineError, OSError, ValueError, KeyError):
        form = ""
    if cache:
        _quant_form_cache[key] = form
    return form


def quant_forms_of(path, cache=True):
    key = str(Path(path))
    if cache and key in _quant_forms_cache:
        return _quant_forms_cache[key]
    try:
        forms = tuple(sorted(detect_quant_forms(key)))
    except (EngineError, OSError, ValueError, KeyError):
        forms = ()
    if cache:
        _quant_forms_cache[key] = forms
    return forms


def _cached_positive(cache, key):
    """缓存里的**正判定**：`unsupported*` 不粘读侧 —— 负判定永远当"没缓存"重新判。

    负判定的语义是「写下它的那份家族清单认不出这发」，不是「这发文件永远不属于任何族」：
    新家族落地、签名修好、容器解reader 补上之后必须能认回来。旧读侧口径是 `if key in fam`，
    负条目于是永久粘住 —— 真机 Z-Image 落地（M-Z1）后，`F:\\models\\diffusion_models\\zimage\\*`
    与 `F:\\models\\loras\\zimage\\**` 的 18+139 发照样报 `unsupported(...)`，Studio 的家族下拉
    与 LoRA 候选全空（只有手动清缓存才能翻篇）。
    读侧口径与 Neo-Studio 清缓存的默认口径逐字一致（`clear_family_cache` 默认只清 `unsupported*`）：
    负条目重判后覆盖写回，正判定照旧只读一次 header（扫盘成本不因这条刀翻倍）。
    """
    val = cache.get(key)
    return None if val is None or str(val).startswith("unsupported") else val


def family_of(path, cache=True):
    """按权重 header 的根键签名反解家族 id（未知家族 = EngineError，由调用侧决定吞不吞）。"""
    key = str(Path(path))
    fam = _load_cache() if cache else {}
    hit = _cached_positive(fam, key)
    if hit:
        return hit
    spec = detect_family(weight_keys(path))
    if cache:
        fam[key] = spec.id
        _save_cache(fam)
    return spec.id


def lora_keys(path):
    """LoRA 文件的键集合（只读 header，不算形状 —— 签名只吃键名，扫盘要快）。"""
    if str(path).lower().endswith(".gguf"):
        from neolab.quant.gguf import gguf_shapes
        return set(gguf_shapes(path))
    return set(read_header(Path(path)))


def lora_family(path, cache=True):
    """按 LoRA 文件的键签名反解家族 id（零命中 = lora_family_unsupported，多命中 = lora_family_ambiguous）。

    与 `family_of` 的区别：`family_of` 吃基模的根键签名，LoRA 文件里没有基模键 ——
    LoRA 的键是 `<基模权重键> + LoRA 尾巴`，判据是各家族声明的 `lora_detect` 钩子
    （契约在 `families/base.py`，实现在 `parts/<资产>/lora.py`，族间互斥的负标记也在家族件里）。
    核心侧只遍历已注册家族收集命中，零命中与多命中都显式失败，不猜、不取第一个。

    **识别 ≠ 注入**：能力位 `capabilities.lora` 关着的家族照样可以命中签名 ——
    命中后能不能注入由 `schema.validate` 的能力位门执法（`capability_unsupported`）。
    文件名与目录名是 hint，不是事实：这里的唯一事实来源是 header 里的键。
    """
    key = str(Path(path))
    fam = _load_cache() if cache else {}
    hit = _cached_positive(fam, key)
    if hit:
        return hit
    keys = lora_keys(key)
    hits = sorted(spec.id for spec in FAMILIES.values()
                  if spec.lora_detect is not None and spec.lora_detect(keys))
    if not hits:
        roots = sorted({k.split(".")[0] for k in keys})[:8]
        raise EngineError("lora_family_unsupported",
                          f"LoRA 键签名无匹配家族：{Path(key).name}（根键 {roots}）；"
                          f"已注册：{sorted(FAMILIES)}",
                          details={"file": Path(key).name, "keys": len(keys), "roots": roots,
                                   "registered": sorted(FAMILIES)})
    if len(hits) > 1:
        raise EngineError("lora_family_ambiguous",
                          f"LoRA 键同时命中 {hits}：{Path(key).name}，请显式指定目标家族",
                          details={"file": Path(key).name, "hits": hits})
    if cache:
        fam[key] = hits[0]
        _save_cache(fam)
    return hits[0]


def adapter_family(path, cache=True):
    """按蒸馏 adapter 文件的键签名反解家族 id（零命中 = adapter_family_unsupported，多命中 = adapter_family_ambiguous）。

    与 `lora_family` 同一纪律、键形互斥：LoRA 签名认 ComfyUI / kohya 键形，adapter 签名认
    家族原生名块路径键（`transformer_blocks.N.<模块>.lora_A/B.weight` + adaln 覆盖；
    负标记 = 别族 LoRA 形态）。adapter 文件与 LoRA 文件同目录（loras/），判族的唯一
    事实来源是 header 里的键 —— 目录名与文件名是 hint。缓存与 `lora_family` 同表，但键加
    `adapter:` 命名空间（同一个路径在 LoRA 与 adapter 两个维度上不互相污染）。
    """
    key = str(Path(path))
    ck = f"adapter:{key}"
    fam = _load_cache() if cache else {}
    hit = _cached_positive(fam, ck)
    if hit:
        return hit
    keys = lora_keys(key)
    hits = sorted(spec.id for spec in FAMILIES.values()
                  if spec.adapter_detect is not None and spec.adapter_detect(keys))
    if not hits:
        roots = sorted({k.split(".")[0] for k in keys})[:8]
        raise EngineError("adapter_family_unsupported",
                          f"adapter 键签名无匹配家族：{Path(key).name}（根键 {roots}）；"
                          f"已注册：{sorted(FAMILIES)}",
                          details={"file": Path(key).name, "keys": len(keys), "roots": roots,
                                   "registered": sorted(FAMILIES)})
    if len(hits) > 1:
        raise EngineError("adapter_family_ambiguous",
                          f"adapter 键同时命中 {hits}：{Path(key).name}，请显式指定目标家族",
                          details={"file": Path(key).name, "hits": hits})
    if cache:
        fam[ck] = hits[0]
        _save_cache(fam)
    return hits[0]


def _component_family(path, kind, cache=True):
    """条件件（`kind` = te / vae）判族：识别口径 = 家族声明的 `<kind>_detect(shapes)` 钩子。

    判据是 **header 的形状**（hidden/ffn/层数/视觉塔在不在/conv 通道/嵌套档），不是键名也不是
    文件名：同一族的量化变体（fp8/int8/nvfp4）键名会变、形状不变；反过来文件名带族名而形状
    不吻合的照样拒（真机有不同谱系的 VAE 逐键同形，也有文件名带档位而解剖是别家的档）。
    缓存与 `family_of` / `lora_family` 同表，但键加 `<kind>:` 命名空间 —— 同一个路径在"基模族"
    与"条件件族"两个维度上可以给出不同答案，裸路径键会互相污染。
    """
    key = str(Path(path))
    ck = f"{kind}:{key}"
    fam = _load_cache() if cache else {}
    hit = _cached_positive(fam, ck)
    if hit:
        return hit
    shapes = header_shapes(key)
    hook = f"{kind}_detect"
    hits = sorted(spec.id for spec in FAMILIES.values()
                  if getattr(spec, hook, None) is not None and getattr(spec, hook)(shapes))
    if not hits:
        roots = sorted({k.split(".")[0] for k in shapes})[:8]
        raise EngineError(f"{kind}_family_unsupported",
                          f"{kind.upper()} 形状签名无匹配家族：{Path(key).name}（根键 {roots}）；"
                          f"已注册：{sorted(FAMILIES)}",
                          details={"file": Path(key).name, "keys": len(shapes), "roots": roots,
                                   "registered": sorted(FAMILIES)})
    if len(hits) > 1:
        raise EngineError(f"{kind}_family_ambiguous",
                          f"{kind.upper()} 形状同时命中 {hits}：{Path(key).name}，请显式指定目标家族",
                          details={"file": Path(key).name, "hits": hits})
    if cache:
        fam[ck] = hits[0]
        _save_cache(fam)
    return hits[0]


def te_family(path, cache=True):
    """按 TE 文件的 header **形状**反解家族 id（零命中 = `te_family_unsupported`，多命中 = `te_family_ambiguous`）。

    与 `lora_family` 的差别：LoRA 的判据是键名尾巴，TE 的判据是**形状档位**（hidden/ffn/层数/
    视觉塔在不在）—— 4B/8B/32B 三档与量化变体靠形状互斥，键名会变。口径 = **装载兼容**：
    签名通过 = 本族的 `load_*_te` 装得下，不是"这发文件出自哪家"（同一解剖的微调共用签名）。
    文件名与目录名是 hint，不是事实。
    """
    return _component_family(path, "te", cache)


def vae_family(path, cache=True):
    """按 VAE 文件的 header **形状**反解家族 id（零命中 = `vae_family_unsupported`，多命中 = `vae_family_ambiguous`）。

    VAE 的判据是解剖（conv 通道 = 2z / 潜通道 z / 一级还是两级嵌套 / quant_conv 形状）：
    16 潜通道解剖（conv1=32、一级索引）被三支图像谱系共用（同一 VAE 谱系），判成某族是
    "这族吃得下"而不是"出处是这族"；64 潜通道解剖（conv1=128 + 两级嵌套）唯一；
    视频（quant_conv 48 -> post_quant_conv 24）与音频（dec_in_proj 32 -> 2048）解剖互斥。
    """
    return _component_family(path, "vae", cache)


def _load_cache():
    if FAMILY_CACHE.is_file():
        try:
            return json.loads(FAMILY_CACHE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_cache(fam):
    FAMILY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    FAMILY_CACHE.write_text(json.dumps(fam, ensure_ascii=False, indent=2), encoding="utf-8")


def _model_error(role, name=None, extra=""):
    if name is None:
        return EngineError("model_role_unknown",
                           f"未知角色 {role!r}；已知：{sorted(ROLE_DIRS)}")
    return EngineError("model_not_found",
                       f"{role} 角色下找不到 {name!r}（{extra}）（根：{MODEL_ROOT}）")


# 请求档 -> 文件名格式串前缀。格式串本身来自家族 RoleSpec.quant_ok（家族声明自己验收过的
# 文件格式），核心只认"量化码直挂档要求权重就是那个码制"这一条通用规则：
#   int8 / fp8 = 量化码直挂 GEMM，权重文件必须带对应格式串；
#   bf16 = 反量化后前向，任何码制都能跑（反量化路恒成立），不设文件要求。
QUANT_FILE_PREFIX = {"int8": "int8", "fp8": "fp8", "nvfp4": "nvfp4", "int4": "int4",
                     "w4a8": "w4a8", "w6a8": "w6a8"}
EXPLICIT_QUANT_FORM = {"w4a8": "w4a8_int8", "w6a8": "w6a8_int8"}


def check_role_quant(role_spec, path, quant):
    """RoleSpec.quant_ok 真执法：请求档与权重 **header 形态**不吻合 = 显式失败，不静默换路。

    码制的事实来源是 header（`.comfy_quant` 的 format 与卷积旋转位、`weight_scale`、
    `weight_scale_2` = nvfp4 全局 scale）—— 文件名会骗人：真机有发文件名叫
    `..._fp8.safetensors`，header 里实测是逐张量 int8 码（带卷积旋转）。
    header 判得出码制就按 header 执法；混合文件按形态集合逐项校验。
    判不出（plain / 未知形态 / header 读不到）退回文件名标记执法（原口径不变）。
    """
    if not role_spec.quant_ok or not quant:
        return
    if str(quant) == "bf16":
        # bf16 档不反量化有码件：码本来就能直挂，反量化只是把尺寸翻倍换一次 bf16 前向。
        # 这一档只给无码制事实的 plain 件；有码件请求它 = 档位错，显式拒。
        forms = quant_forms_of(path)
        coded = [f for f in forms if FORM_QUANT.get(f)]
        if coded:
            raise EngineError("quant_file_mismatch",
                              f"bf16 档不反量化有码件：{role_spec.role} 权重是 {quant_form_of(path)}，"
                              f"码直挂即可；bf16 档只给无码制事实的 plain 件：{Path(path).name}",
                              details={"role": role_spec.role, "quant": str(quant),
                                       "header_form": quant_form_of(path),
                                       "header_forms": list(forms),
                                       "file": Path(path).name,
                                       "quant_ok": list(role_spec.quant_ok)})
        return
    prefix = QUANT_FILE_PREFIX.get(str(quant))
    if not prefix:
        return
    markers = [str(m).lower() for m in role_spec.quant_ok if str(m).lower().startswith(prefix)]
    if not markers:
        raise EngineError("quant_unsupported",
                          f"{role_spec.role} 声明 {list(role_spec.quant_ok)}，"
                          f"请求档 {str(quant)!r} 无对应文件格式")
    forms = quant_forms_of(path)
    form = quant_form_of(path)
    requested = str(quant)
    if requested in EXPLICIT_QUANT_FORM:
        required = EXPLICIT_QUANT_FORM[requested]
        allowed = {required} | {f for f in forms if f.startswith("int8")}
        if required not in forms or any(f not in allowed for f in forms):
            raise EngineError("quant_file_mismatch",
                              f"{requested} 档要求 {role_spec.role} 权重是 {required}，"
                              f"header 形态是 {form}：{Path(path).name}",
                              details={"role": role_spec.role, "quant": requested,
                                       "header_form": form, "header_forms": list(forms),
                                       "file": Path(path).name,
                                       "quant_ok": list(role_spec.quant_ok)})
        return
    if len(forms) > 1:
        grouped = {f for f in forms if FORM_QUANT.get(f) == "int4"}
        if requested == "int4":
            allowed = grouped | {f for f in forms if f.startswith("int8")}
            if set(forms) <= allowed and grouped:
                return
        elif all(FORM_QUANT.get(f, "") == requested for f in forms):
            return
        raise EngineError("quant_file_mismatch",
                          f"{requested} 档不能直接挂载混合码制文件：{Path(path).name}",
                          details={"role": role_spec.role, "quant": requested,
                                   "header_form": form, "header_forms": list(forms),
                                   "file": Path(path).name,
                                   "quant_ok": list(role_spec.quant_ok)})
    form_quant = FORM_QUANT.get(form, "")
    if form_quant and form_quant != "plain":
        if form_quant != str(quant):
            raise EngineError("quant_file_mismatch",
                              f"{quant} 档要求 {role_spec.role} 权重是 {prefix} 码直挂，"
                              f"header 形态是 {form}：{Path(path).name}",
                              details={"role": role_spec.role, "quant": str(quant),
                                       "header_form": form, "file": Path(path).name,
                                       "quant_ok": list(role_spec.quant_ok)})
        return
    name = Path(path).name.lower()
    if not any(m in name for m in markers):
        raise EngineError("quant_file_mismatch",
                          f"{quant} 档要求 {role_spec.role} 权重文件名含 {markers}"
                          f"（header 形态 {form or 'unknown'} 判不出码制），收到 {Path(path).name}",
                          details={"role": role_spec.role, "quant": str(quant),
                                   "markers": markers, "file": Path(path).name,
                                   "header_form": form,
                                   "quant_ok": list(role_spec.quant_ok)})


# 条件件角色 -> 家族签名钩子（其余角色不闸：tae / upscaler / lora / controlnet 的解剖
# 不归任何一族的条件件验收，也没有对应的装载契约）
COMPONENT_ROLE_KIND = {"te": "te", "vae": "vae", "video_vae": "vae", "audio_vae": "vae"}


def check_role_family(role_spec, path, spec):
    """条件件（TE/VAE）的家族真执法：文件解剖不是本族的 = `component_family_mismatch`，不静默混搭。

    与 `check_role_quant` 同一条哲学：装错条件件（给 4B 条件件的族塞 8B TE、给 64 潜通道族塞
    16 潜通道 VAE）本来要到装载期才炸（形状/键名不吻合），这里在解析期就拿族名报错。
    只闸家族声明了 `te_detect` / `vae_detect` 的角色（`COMPONENT_ROLE_KIND`），
    目录名与文件名不参与判定（证据 = header 形状）。
    """
    kind = COMPONENT_ROLE_KIND.get(role_spec.role)
    if kind is None:
        return
    hook = getattr(spec, f"{kind}_detect", None)
    if hook is None:
        return
    if hook(header_shapes(path)):
        return
    try:
        got = _component_family(path, kind, cache=False)
    except EngineError as exc:
        got = f"unsupported({exc.code})"
    raise EngineError("component_family_mismatch",
                      f"{role_spec.role} 文件不是 {spec.id} 家族的 {kind.upper()}"
                      f"（判族结果 {got}）：{Path(path).name}",
                      details={"role": role_spec.role, "kind": kind, "family": spec.id,
                               "detected": got, "file": Path(path).name})


def resolve_model(role, name):
    """相对名（文件名/目录名）或绝对路径 -> 绝对路径。找不到 = model_not_found。

    目录角色（`DIR_ROLES`）解析目标是目录：绝对路径收 is_dir、相对名只在角色
    目录直挂候选里找（目录不做 rglob 递归——遍历代价与「目录名即路径尾」的
    口径都不划算；找不到就显式报，不猜）。
    """
    if role not in ROLE_DIRS:
        raise _model_error(role)
    p = Path(name)
    dir_role = role in DIR_ROLES
    if p.is_absolute():
        if (p.is_dir() if dir_role else p.is_file()):
            return p
        raise _model_error(role, name, "绝对路径不存在")
    dirs = [MODEL_ROOT / d for d in ROLE_DIRS[role]]
    for d in dirs:
        cand = d / name
        ok = cand.is_dir() if dir_role else cand.is_file()
        if ok:
            return cand
    if dir_role:
        raise _model_error(role, name)
    hits = sorted(p for d in dirs if d.is_dir()
                  for p in d.rglob(name) if p.is_file())
    if hits:
        return hits[0]
    raise _model_error(role, name)


def family_default_file(spec):
    """家族出厂 DiT 文件在盘上的绝对路径（找不到给 None，不抛）。

    `RoleSpec.default` 多是**裸文件名**（不带族名的出厂件名），真件常在 `diffusion_models/<族名>/`
    子目录里 —— 解析必须走 `resolve_model` 的同一发口径（角色目录 + 目录递归兜底），
    按目录硬拼会全部落空。CI 机器 / 换模型根 / 家族无默认件时返回 None，由调用侧自己退档。
    """
    from neolab.families.base import EngineError
    role = next((r for r in spec.roles if r.role == "dit"), None)
    if role is None or not role.default:
        return None
    try:
        return resolve_model("dit", role.default)
    except EngineError:
        return None


def _catalog_hints(family, role=""):
    """取件指引（尽力而为）：清单可查才给 dict；查不到 / 清单坏了给空 —— 报错增强不能炸报错本身。"""
    try:
        from neolab.core import catalog
        return catalog.hint_for(family, role)
    except Exception:
        return {}


def resolve_models(req, spec):
    """role -> 绝对路径。家族 RoleSpec 的 default 兜底，缺失必填角色 = model_required。

    可选角色（required=False）缺省件不在盘 = 跳过不挡：家族侧按角色缺席处理，
    解码段对显式请求（req.tae / req.upscale 一类）另有显式拒兜底；请求点名该角色仍挡。

    两个角色级执法（都在解析期，不等装载期）：
      `check_role_quant`  —— DiT 的请求档与权重码制（header 事实）吻合；
      `check_role_family` —— 条件件（te/vae/video_vae/audio_vae）的解剖是本族的（家族形状签名）。
    找不到模型的报错带清单增强（`details.catalog`：公开双源哪一发能顶 + 建议取件命令），
    用户拿到的不再是一句「找不到文件」。
    """
    out = {}
    for r in spec.roles:
        explicit = r.role in req.models
        name = req.models.get(r.role, r.default)
        if not name:
            if r.required:
                raise EngineError("model_required",
                                  f"{spec.id} 家族需要 {r.role} 模型（请求未给，家族也无默认）",
                                  details={"family": spec.id, "role": r.role,
                                           "catalog": _catalog_hints(spec.id, r.role)})
            continue
        try:
            out[r.role] = resolve_model(r.role, name)
        except EngineError as exc:
            if exc.code == "model_not_found" and not r.required and not explicit:
                # 可选角色、家族缺省件不在盘：跳过不挡。家族侧按角色缺席处理（tae / upscaler
                # 只在请求显式要它们时才装载使用，解码段另有显式拒兜底）；点名要它仍挡。
                continue
            if exc.code == "model_not_found":
                hints = _catalog_hints(spec.id, r.role)
                if hints:
                    exc.details["catalog"] = hints
            raise
        if r.role == "dit":
            check_role_quant(r, out[r.role], getattr(req, "quant", None))
        check_role_family(r, out[r.role], spec)
    return out


def family_of_request(req, registry_roles=ROLE_DIRS):
    """只做**家族定位**（spec）：不解析角色文件、不校验码制，也不做能力执法。

    `resolve_request` 的前半段就是这条，抽成公开函数是为了让「定位」与「执法」分开各有落点：
    调用侧（CLI 的出厂码制档、前端的默认档）只要「这一发属于哪一族」，不该被迫吃一遍
    `resolve_models` 的角色解析与码制执法。执法照旧只在入队前的 `resolve_request` 跑一次。

    角色名只准出现在这里与家族声明里（`tests/test_engine_pipeline.py` 的角色字面量守卫口径）。
    """
    from neolab.families.base import EngineError, get_family
    from neolab.core.schema import resolve_family
    if req.models.get("dit"):
        return resolve_family(req, weight_keys(resolve_model("dit", req.models["dit"])))
    if req.family != "auto":
        return get_family(req.family)
    raise EngineError("model_required",
                      'family="auto" 需要 models.dit（用权重 header 的根键签名反解家族）')


def resolve_request(req, registry_roles=ROLE_DIRS):
    """(spec, paths)：显式家族直接取 spec；auto 家族必须有 models.dit 供 header 反解。"""
    spec = family_of_request(req, registry_roles=registry_roles)
    if not getattr(req, "attn", ""):
        from neolab.families.base import default_attn_for
        req.attn = default_attn_for(spec)   # 空 = 家族首个可用档（执行体拿到的总是具体档）
    name = req.models.get("dit")
    paths = resolve_models(req, spec)
    if name:
        paths["dit"] = resolve_model("dit", name)
    return spec, paths


def _vae_kind_of_path(path, cache=False):
    """VAE 的形状 kind（image / video / audio）；认不出 / 容器读不动 -> 空串（不炸清单）。

    与 `vae_family` 走同一条匹配路（家族签名先定家族，再由该家族的 `vae_kind` 钩子定 kind）：
    形状是唯一事实来源，文件名区分视频/音频 = hint 不是事实。
    """
    try:
        family = _component_family(path, "vae", cache)
        spec = FAMILIES.get(family)
        if spec is None or spec.vae_kind is None:
            return ""
        return spec.vae_kind(header_shapes(path)) or ""
    except (EngineError, OSError, ValueError, KeyError):
        return ""


def vae_kind_of(path, cache=True):
    """VAE 的形状 kind："image" / "video" / "audio"；认不出或容器读不动 -> 空串。

    与 `vae_family` 同表缓存（键带 `vae_kind:` 命名空间，与基模/条件件维度互不污染）。
    """
    key = str(Path(path))
    ck = f"vae_kind:{key}"
    fam = _load_cache() if cache else {}
    if ck in fam:
        return fam[ck]
    kind = _vae_kind_of_path(key, cache=False)
    if cache:
        fam[ck] = kind
        _save_cache(fam)
    return kind


def _adapter_variant_of_path(path, cache=False):
    """adapter 的形态档（phase1 / dwd 一类，词表住家族声明）；认不出 / 容器读不动 -> 空串（不炸清单）。

    与 `adapter_family` 走同一条匹配路（家族签名先定家族，再由该家族的 `adapter_variant`
    钩子定形态档）：header 键是唯一事实来源，文件名里的 `2step` / `dwd` 是 hint 不是事实。
    """
    try:
        family = adapter_family(path, cache)
        spec = FAMILIES.get(family)
        if spec is None or spec.adapter_variant is None:
            return ""
        return str(spec.adapter_variant(lora_keys(path)) or "")
    except (EngineError, OSError, ValueError, KeyError):
        return ""


def adapter_variant_of(path, cache=True):
    """adapter 的形态档："phase1" / "dwd" 一类（家族词表）；认不出或容器读不动 -> 空串。

    与 `adapter_family` 同表缓存（键带 `adapter_variant:` 命名空间，与基模/LoRA/条件件
    维度互不污染）。前端 D7 预收显隐吃这一枚，执法权威仍在家族 `validate_request`。
    """
    key = str(Path(path))
    ck = f"adapter_variant:{key}"
    fam = _load_cache() if cache else {}
    if ck in fam:
        return fam[ck]
    variant = _adapter_variant_of_path(key, cache=False)
    if cache:
        fam[ck] = variant
        _save_cache(fam)
    return variant


def _component_cached(cache, kind, path, fn):
    """`list_models` 的条件件条目：缓存键带 `<kind>:` 命名空间（与基模/LoRA 同表不串）。"""
    ck = f"{kind}:{path}"
    if _cached_positive(cache, ck) is None:
        try:
            cache[ck] = fn(path, cache=False)
        except EngineError as exc:
            cache[ck] = f"unsupported({exc.code})"
        except (OSError, ValueError, KeyError):
            cache[ck] = "unsupported(container_unreadable)"
    return cache[ck]


# ---------------- `list_models` 的进程内 memo（桌面端「初始化很慢」的真身） ----------------
# 签名缓存只粘**正判定**（`_cached_positive`：负判定永远当没缓存重判，口径见 docs/engine_api.md）。
# 代价是「家族清单认不出的那些发」每次请求都要重读 header —— 真机 `F:\models` 实测 51 发这种
# DiT，一发 `header_shapes`（连 `.comfy_quant` 层表）0.6~0.7 秒 → 一发清单三十多秒。
# Neo-Studio 的模型面板与首页卡片弹窗每次开都打这一发，且跑在 aiohttp 事件循环里 = 整屏陪着卡。
# memo 的口径是「**同指纹不重判**」，不是「负判定变粘」：
#   指纹 = 模型根 + 全库权重文件 (相对路径, mtime_ns, size) + 签名缓存文件 (mtime_ns, size)
#          + 已注册家族集 + `detect` 位
# 新权重落盘、清过签名缓存、注册了新家族、换了模型根 —— 指纹立刻变，照旧逐发重判（三条坑不破）。
# 算指纹的代价 = 一次扫盘 + 逐文件 stat（实测 2742 文件 0.15 秒，比一发 DiT header 便宜四个量级）。
_MODELS_MEMO: dict = {}
_MODELS_LOCK = threading.Lock()


def _cache_stamp() -> tuple:
    """签名缓存文件的指纹（不存在 = (0, 0)）：清缓存 / 重扫写盘 = 指纹变。"""
    try:
        st = Path(str(FAMILY_CACHE)).stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def _families_stamp() -> tuple:
    """已注册家族集的指纹：签名判据随家族清单变，新家族落地必须立刻重判。"""
    return (len(FAMILIES), "|".join(sorted(FAMILIES)))


def _files_stamp(files) -> tuple:
    """全库权重文件的内容指纹（路径 + mtime_ns + size）；读不动的条目记 `<gone>`（删除也要变指纹）。

    `files` = `quant/model_index.scan` 的条目（dict，`path` 是绝对路径）；也收裸路径串（测试口径）。
    """
    h = hashlib.blake2b(digest_size=16)
    n = 0
    for e in files:
        p = str(e.get("path") if isinstance(e, dict) else e)
        try:
            st = Path(p).stat()
        except OSError:
            h.update(b"<gone>")
            continue
        h.update(f"{p}|{st.st_mtime_ns}|{st.st_size}".encode())
        n += 1
    return (h.hexdigest(), n)


def list_models(root=None, detect=True):
    """扫盘 + 缓存家族签名。返回 [{name, path, role, engine_family, vae_kind, quant, quant_form, size_gb}]。

    进程内 memo 见上方 `_MODELS_MEMO` 处说明；返回值是缓存行的**浅拷贝**，
    调用侧（Neo-Studio 的规则合并）就地改字段不会污染缓存。
    `root` 缺省在**调用期**读 `MODEL_ROOT`（不是 import 期定格：`set_model_root`
    显式覆盖后这里跟着走）。
    """
    root = Path(root) if root is not None else MODEL_ROOT
    files = scan(root)
    stamp = _files_stamp(files)
    key = (str(root), bool(detect), stamp, _cache_stamp(), _families_stamp())
    hit = _MODELS_MEMO.get(key)
    if hit is not None:
        return [dict(e) for e in hit]
    with _MODELS_LOCK:
        hit = _MODELS_MEMO.get(key)   # 双检：等锁期间别人已经扫完（桌面端后台线程 + 事件循环并发）
        if hit is not None:
            return [dict(e) for e in hit]
        rows = _scan_models(root, files, detect)
        # 扫描会写签名缓存：存键用**写完之后**的指纹，下一次同状态请求才命中
        _MODELS_MEMO.clear()
        _MODELS_MEMO[(str(root), bool(detect), stamp, _cache_stamp(), _families_stamp())] = rows
        return [dict(e) for e in rows]


def _scan_models(root, files, detect=True):
    """`list_models` 的真扫描体（memo 未命中时才跑）：逐发 header 签名 + 写缓存。"""
    cache = _load_cache()
    entries = []
    for e in files:
        # vdn/ 下的 stage 内部件不进清单：目录角色的候选是 **stage 目录**（resolve_model
        # 收目录名/绝对路径），文件行（adapter_model.safetensors 之类）选了也解析不到，
        # 目录行在循环后按 vdn/ 直挂目录补。
        if e["family"] == "vdn":
            continue
        role = INDEX_ROLE.get(e["family"], e["family"])
        engine_family = "n/a"
        vae_kind_val = ""
        if detect and role == "dit":
            key = e["path"]
            if _cached_positive(cache, key) is None:
                try:
                    cache[key] = detect_family(set(header_shapes(key))).id
                except EngineError as exc:
                    cache[key] = f"unsupported({exc.code})"
                except (OSError, ValueError, KeyError) as exc:
                    # 容器读不动就记成不支持，不许炸整份清单：真机 `wan2.1-i2v-14b-480p-Q6_K.gguf`
                    # 是 K-quant 码制（`quant/gguf.py` 显式拒绝），扫盘时必须活着。
                    cache[key] = "unsupported(container_unreadable)"
            engine_family = cache[key]
        elif detect and role == "te":
            # TE 没有基模键，走家族自声明的 `te_detect` 形状签名（`te_family`）。
            engine_family = _component_cached(cache, "te", e["path"], te_family)
        elif detect and role in ("vae", "video_vae", "audio_vae"):
            # VAE 同理：`vae_detect` 形状签名（16/64 潜通道与双流视频/音频 VAE 的解剖互斥），
            # 再由该家族的 `vae_kind` 钩子说出这发是 image / video / audio —— 选择器看视频/音频
            # 两格的候选就靠这一枚字段（文件名区分 = hint 不是事实）。
            engine_family = _component_cached(cache, "vae", e["path"], vae_family)
            vae_kind_val = _component_cached(cache, "vae_kind", e["path"], _vae_kind_of_path)
        elif detect and role == "lora":
            # LoRA 没有基模键，走家族自声明的 `lora_detect` 签名（`lora_family`）。
            # 目录名与文件名里的族名是 hint：签名只认 header 的键。实测有发文件名带 `2.1`
            # 而键形是双流（1.x）形 —— 按文件名分族会把 LoRA 分错家。
            # LoRA 签名零命中 ≠ 终路：蒸馏 adapter（家族原生名键形）也住 loras/ 目录，
            # `adapter_detect` 签名命中就把该行 role 改标成 `adapter`（前端的 adapter 格
            # 靠这一枚列候选），否则 adapter 永远落「认不出的 LoRA」、家族 adapter 格空着。
            key = e["path"]
            akey = f"adapter:{key}"
            if _cached_positive(cache, akey) is not None:
                role = "adapter"          # 上一发已判成 adapter：直接改标，不重读 header
                engine_family = cache[akey]
            elif _cached_positive(cache, key) is not None:
                engine_family = cache[key]
            else:
                try:
                    cache[key] = lora_family(key, cache=False)
                    engine_family = cache[key]
                except EngineError as exc:
                    try:
                        cache[akey] = adapter_family(key, cache=False)
                        role = "adapter"
                        engine_family = cache[akey]
                    except EngineError:
                        cache[key] = f"unsupported({exc.code})"
                        engine_family = cache[key]
                    except (OSError, ValueError, KeyError):
                        cache[key] = "unsupported(container_unreadable)"
                        engine_family = cache[key]
                except (OSError, ValueError, KeyError):
                    cache[key] = "unsupported(container_unreadable)"
                    engine_family = cache[key]
        quant_form = ""
        if role == "dit":
            # 量化形态落进签名缓存（`qform:` 命名空间，含 `plain`）：正判定跨进程复用，
            # 换进程不再重读 header。读不动给空串 = **不落盘**（空串是"读不到"，落盘就粘成事实）。
            qkey = f"qform:{e['path']}"
            if qkey not in cache:
                form = quant_form_of(e["path"], cache=False)
                if form:
                    cache[qkey] = form
            quant_form = cache.get(qkey, "")
        adapter_variant_val = ""
        if role == "adapter":
            # 形态档（phase1 / dwd 一类，词表住家族声明）落 `adapter_variant:` 命名空间：
            # 只粘**正判定**，空串（认不出 / 家族没声明钩子）不落盘 —— 新家族或钩子落地后
            # 必须能认回来（与 `_cached_positive` 同一口径）。前端的 D7 预收显隐吃这一枚。
            vkey = f"adapter_variant:{e['path']}"
            variant = str(cache.get(vkey) or "")
            if not variant:
                variant = _adapter_variant_of_path(e["path"], cache=False)
                if variant:
                    cache[vkey] = variant
            adapter_variant_val = variant
        entries.append({"name": Path(e["path"]).name, "path": e["path"], "role": role,
                        "engine_family": engine_family, "vae_kind": vae_kind_val,
                        "adapter_variant": adapter_variant_val,
                        "quant": e["format_hint"],
                        "quant_form": quant_form, "size_gb": e["size_gb"]})
    # vdn_stage 目录角色的候选 = vdn/ 直挂目录（目录名即候选，不做 rglob 递归找 stage——
    # 目录名即路径尾的口径与 resolve_model 一致）。**不是 stage 的目录不上清单**：官方发布
    # 目录必带 model_spec.json（装载侧 load_vdn_stage 的第一件必需件）；误落 vdn/ 的权重
    # bundle 一类不是 stage，上候选清单 = 把用户引向装载期显式拒（stage 目录不完整）。
    vdn_root = root / "vdn"
    if vdn_root.is_dir():
        for d in sorted(vdn_root.iterdir()):
            # 隐藏目录（.cache 一类下载缓存）不是 stage：目录角色候选只出直挂的发布目录
            if not d.is_dir() or d.name.startswith("."):
                continue
            if not (d / "model_spec.json").is_file():
                continue
            total = 0
            for f in d.rglob("*"):
                try:
                    if f.is_file():
                        total += f.stat().st_size
                except OSError:
                    continue
            entries.append({"name": d.name, "path": str(d), "role": "vdn_stage",
                            "engine_family": "n/a", "vae_kind": "", "adapter_variant": "",
                            "quant": "plain", "quant_form": "",
                            "size_gb": round(total / 1024**3, 2)})
    if detect:
        _save_cache(cache)
    return entries


def resolve_video_request(req, registry_roles=ROLE_DIRS):
    """视频请求的 (spec, paths)：与图像同一条解析链，角色集由家族 RoleSpec 自己声明。

    核心不认视频家族名：`family="auto"` 走 dit header 反解，`models` 里的
    video_vae / audio_vae / upscaler 由 ROLE_DIRS 解析成绝对路径。
    """
    return resolve_request(req, registry_roles=registry_roles)
