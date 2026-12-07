"""路径与配置：**一个数据目录装下一切**（input / output / logs / configs / run / 窗口几何）。

目录口径：
- 数据目录默认 = `<安装目录>/data`（ComfyUI 式：便携 exe 放哪个盘，数据就跟着走哪个盘）；
- 解析顺序 **环境变量 > 锚点指针 > 安装目录默认 > 回落**：安装目录不可写（装进 Program Files
  这类只读位置）自动回落 `%APPDATA%\\Neo-Studio-Desktop\\data`，原因登记进 `data_dir_note()`；
- 设置页显式指定的数据目录优先且**不回落**：保存时就校验可建可写；
- 迁移 = 挪一个目录。锚点（`%APPDATA%\\Neo-Studio-Desktop\\configs\\studio_config.json`）只存
  `data_dir` 指针与旧版遗留数据，旧设置首次启动继承过来，不丢配置。

对应 docs/engine_gaps.md 第 4 项「路径配置化」。
"""
import json
import os
from pathlib import Path

APP_NAME = "Neo-Studio-Desktop"
DEFAULT_ENGINE_LAB = Path(r"D:\Work\projects\neolab\engine")
DEFAULT_MODEL_ROOT = Path(r"F:\models")
DEFAULT_PORT = 8765
DATA_DIRNAME = "data"
# 引擎仓库根的两级探测（随包形态 `<安装目录>/engine`、开发形态「安装目录同级 engine」= monorepo `neolab/engine`）；
# 解析顺序见 engine_lab_root()：环境变量 > 设置键 > 探测 > 本机默认。
ENGINE_DIRNAME = "engine"
# 可重生成缓存根：引擎家族签名缓存落这里（换数据目录 = 缓存跟着走，不污染安装目录）。
CACHE_DIRNAME = "cache"
FAMILY_CACHE_NAME = "engine_model_families.json"
INPUT_DIRNAME = "input"
OUTPUT_DIRNAME = "output"
LOGS_DIRNAME = "logs"
CONFIGS_DIRNAME = "configs"
RUN_DIRNAME = "run"
# 业务数据根（迁移自源端 studio/plugin_paths.py）：只搬代码口径，不继承源端用户资产。
GALLERY_DIRNAME = "gallery"
PROMPTS_DIRNAME = "prompts"
SKILLS_DIRNAME = "skills"
RECIPES_DIRNAME = "recipes"
CANVAS_DIRNAME = "canvas"
# 云端素材根的本地缓存：索引 + 取用过的文件 + 缩略图，只落这一层（M9c）。
CLOUD_DIRNAME = "cloud"
# 3D 姿势（M13）：数据根这一层是**可写数据**（本机姿势存档 + 同步脚本灌的全量产物），
# 随包那一份是**只读资产**（仓库根 pose/dist，打包带走）。两级的分工见 pose_dist_dirs()。
POSE_DIRNAME = "pose"
POSE_DIST_DIRNAME = "dist"
POSE_SCENES_DIRNAME = "scenes"
POSE_LIB_DIRNAME = "lib"
# 任务中心的持久历史（M16）：一份 SQLite，随数据根走（换数据目录 = 历史跟着走）。
TASKS_DBNAME = "tasks.db"


def _read_json(p: Path) -> dict:
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(p: Path, payload: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def anchor_dir() -> Path:
    """迁移锚点：%APPDATA%\\Neo-Studio-Desktop。只存 `data_dir` 指针与旧版遗留数据，永不迁。"""
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / APP_NAME


def pointer_path() -> Path:
    return anchor_dir() / CONFIGS_DIRNAME / "studio_config.json"


def install_root() -> Path:
    """应用安装目录：环境变量 → 服务包上两级目录 → 锚点目录。

    dev 形态 `…/app/neostudio/paths.py` → 仓库根；打包形态 `<exe 目录>/app/neostudio/paths.py`
    → exe 所在目录。桌面壳另用 `NEO_STUDIO_INSTALL_DIR` 把 exe 目录显式传进来。
    """
    env = os.environ.get("NEO_STUDIO_INSTALL_DIR")
    if env:
        return Path(env)
    cand = Path(__file__).resolve().parents[2]
    return cand if cand.is_dir() else anchor_dir()


def writable(dirpath: Path) -> bool:
    """能建能写才算可写：只读位置（Program Files）、不存在的盘、坏路径一次判掉。"""
    try:
        dirpath.mkdir(parents=True, exist_ok=True)
        probe = dirpath / ".neo-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


_RESOLVED: dict = {}
# apply_engine_env() 把生效根写进环境变量后，「是谁让它生效的」这一句不能跟着翻成「环境变量钉的」：
# 生效链里真正的那一层记在这里，来源上报只认它。
_APPLIED_SOURCES: dict = {}


def reset_path_cache() -> None:
    """清解析缓存：测试里 monkeypatch 环境变量后必须重解析，保存设置后也走这一条。"""
    _RESOLVED.clear()
    _APPLIED_SOURCES.clear()


def _resolve_data_dir(env: str, pinned: str) -> tuple[Path, str]:
    if env:
        return Path(env), ""
    if pinned:
        return Path(pinned), ""   # 锚点指针：用户迁过目录，指哪打哪
    default = install_root() / DATA_DIRNAME
    if writable(default):
        return default, ""
    fallback = anchor_dir() / DATA_DIRNAME
    writable(fallback)
    return fallback, f"安装目录不可写，数据目录已回落：{default} → {fallback}"


def _data_resolved() -> tuple[Path, str]:
    env = (os.environ.get("NEO_STUDIO_DATA") or "").strip()
    pinned = "" if env else str(_read_json(pointer_path()).get("data_dir") or "").strip()
    key = (env, pinned, str(install_root()))
    if key not in _RESOLVED:
        _RESOLVED[key] = _resolve_data_dir(env, pinned)
    return _RESOLVED[key]


def data_dir() -> Path:
    """数据目录：输入 / 输出 / 日志 / 配置 / 握手 / 窗口几何全在这一个目录里。"""
    return _data_resolved()[0]


def data_dir_note() -> str:
    """非空就是「发生了回落」，设置页与 /studio/info 原样显示。"""
    return _data_resolved()[1]


def configs_dir() -> Path:
    return data_dir() / CONFIGS_DIRNAME


def logs_dir() -> Path:
    return data_dir() / LOGS_DIRNAME


def run_dir() -> Path:
    return data_dir() / RUN_DIRNAME


def input_root() -> Path:
    """输入目录：上传素材落这里，素材方块也从这里挑（ComfyUI 的 input 语义）。"""
    return data_dir() / INPUT_DIRNAME


def out_root() -> Path:
    """产物目录：引擎出片落这里，产物文件服务只允许这一根内。"""
    return data_dir() / OUTPUT_DIRNAME


def uploads_root() -> Path:
    """上传落点 = 输入目录；旧名保留给既有调用点。"""
    return input_root()


def gallery_dir() -> Path:
    """素材库根：产物与上传素材的浏览树（迁移自源端 gallery 根，数据根隔离，不继承源端资产）。"""
    return data_dir() / GALLERY_DIRNAME


def prompts_dir() -> Path:
    """提示词库根：条目 = `.txt` + 同名封面 + `tags.json` 索引。"""
    return data_dir() / PROMPTS_DIRNAME


def skills_dir() -> Path:
    """技能根（数据侧）：用户自建技能落 `custom/`。预设技能不在这里 —— 见 packaged_skills_dir()。"""
    return data_dir() / SKILLS_DIRNAME


def packaged_skills_dir() -> Path:
    """预设技能根（随包只读资产）：`<安装目录>/skills/presets/<id>/skill.md`。

    预设技能是**资产**不是**数据**：数据根整目录进 `.gitignore`（换机器/新克隆就没了），
    而技能本体要跟着包走。口径照源端 `studio/skills/` —— 预设池在包内、只读，
    用户自建在数据根、可写。dev 形态 = 仓库根 `skills/`；打包形态 = exe 同级 `skills/`。
    """
    env = os.environ.get("NEO_STUDIO_PACKAGED_SKILLS")
    if env:
        return Path(env)
    return install_root() / SKILLS_DIRNAME


def packaged_skills_presets_dir() -> Path:
    return packaged_skills_dir() / "presets"


def skills_custom_dir() -> Path:
    return skills_dir() / "custom"


def recipes_dir() -> Path:
    """配方根：`custom/` 优先于 `presets/`，配方 = `recipe.json` + `assets/`。"""
    return data_dir() / RECIPES_DIRNAME


def recipes_custom_dir() -> Path:
    return recipes_dir() / "custom"


def recipes_presets_dir() -> Path:
    return recipes_dir() / "presets"


def canvas_dir() -> Path:
    """画布根：一张画布一个 `<id>.json`，`index.json` 是**可删的缓存**。"""
    return data_dir() / CANVAS_DIRNAME


def cloud_dir() -> Path:
    """云端素材根的本地缓存：主索引、目录索引、取用过的原文件与缩略图缓存。"""
    return data_dir() / CLOUD_DIRNAME


def pose_dir() -> Path:
    """姿势根（数据侧）：`scenes/` 是本机姿势存档，`dist/` 是同步脚本灌进来的全量产物。"""
    return data_dir() / POSE_DIRNAME


def pose_scenes_dir() -> Path:
    """本机姿势存档：一份 `.json` 是一整场（素体 + 道具 + 相机），由姿势页序列化交回。"""
    return pose_dir() / POSE_SCENES_DIRNAME


def pose_lib_dir() -> Path:
    """随包姿势库（整场预设库）：`<数据根>/pose/lib`，由 `tools/sync_pose_lib.ps1` 同步进来。

    与 `scenes/` 的分工：这一级是**只读资产**（姿势仓库的预设集 + 本地集合并结果，含
    `index.json` / `poses/` / `preview/`），后端全程只读它，「存为姿势」写的还是 `scenes/`。
    """
    return pose_dir() / POSE_LIB_DIRNAME


def packaged_pose_dir() -> Path:
    """随包姿势包（只读资产）：`<安装目录>/pose/dist`，与预设技能同一口径。

    姿势包是 three.js 的 vite 产物 + 两具 CC0 素体，**资产**不是**数据**：数据根整目录进
    `.gitignore`（换机器/新克隆就没了），随包副本要跟着包走。dev 形态 = 仓库根 `pose/dist`；
    打包形态 = exe 同级 `pose/dist`（`packaging/build.ps1` 拷进去）。
    """
    env = os.environ.get("NEO_STUDIO_PACKAGED_POSE")
    if env:
        return Path(env)
    return install_root() / POSE_DIRNAME / POSE_DIST_DIRNAME


def pose_dist_dirs() -> list:
    """姿势包的两级落点（数据根优先，随包副本兜底）—— 与预设技能「数据池优先于包内池」同一条。

    数据根那份是 `tools/sync_pose_dist.ps1` 灌进来的全量产物（含 Mixamo / SMPL 派生素体，
    授权条款不在我们手里，只在本机用）；随包那份是授权干净的最小副本（两具 CC0 基座）。
    伺服与状态探测都按这一份顺序找，先命中谁就用谁。
    """
    return [pose_dir() / POSE_DIST_DIRNAME, packaged_pose_dir()]


def pose_dist_dir() -> Path | None:
    """当前生效的姿势包目录：两级里第一份带 `index.html` 的；都没有给 None（页面出安装指引）。"""
    for cand in pose_dist_dirs():
        if (cand / "index.html").is_file():
            return cand
    return None


def geometry_path() -> Path:
    return data_dir() / "window.json"


def tasks_db() -> Path:
    """任务中心的持久历史（SQLite）：引擎队列是进程内存的，重启即空 —— 历史落这一份。

    与参考端 `studio/task_center.py` 同职责（参考端落 `<数据根>/configs/tasks.db`，目标端数据根
    只装数据、`configs/` 专放设置，这份历史是数据不是设置，落数据根根目录）。
    """
    return data_dir() / TASKS_DBNAME


def _config_value(key: str) -> str:
    """设置里那一格的值：只当「用户显式钉过的根」，空串 = 没钉（继续走探测）。"""
    return str(load_config().get(key) or "").strip()


def _resolve_root(env_value: str, pinned: str, candidates: list, default: Path) -> tuple[Path, str]:
    """根的解析：环境变量 > 设置键 > 探测（随包 / 安装目录同级）> 本机默认。

    `source` 要一路带到设置页：从 0 起步的机器上，「引擎仓库根」显示的是 F: 盘那条默认值时，
    用户必须看得见它是**默认兜底**而不是自己钉的那一格。
    """
    if env_value:
        return Path(env_value), "env"
    if pinned:
        return Path(pinned), "config"
    root = install_root()
    for cand in candidates:
        if cand.is_dir():
            return cand, "packaged" if cand.parent == root else "probe"
    return default, "default"


def _root_of(cfg_key: str, env_name: str, default: Path, candidates=None) -> tuple[Path, str]:
    key = ("root", cfg_key, (os.environ.get(env_name) or "").strip(), _config_value(cfg_key))
    if key not in _RESOLVED:
        path, source = _resolve_root(key[2], key[3], list(candidates() if candidates else []), default)
        if source == "env":
            # 环境变量是我们自己（apply_engine_env）写下的：来源要说生效链里真正那一层，不许翻成「环境变量钉的」
            source = _APPLIED_SOURCES.get(cfg_key) or "env"
        _RESOLVED[key] = (path, source)
    return _RESOLVED[key]


def _engine_lab_candidates() -> list:
    """默认根的两级探测：随包 `<安装目录>/engine`（便携形态）→ 安装目录同级 `engine`（开发形态 = monorepo `neolab/engine`）。"""
    root = install_root()
    return [root / ENGINE_DIRNAME, root.parent / DEFAULT_ENGINE_LAB.name]


def engine_lab_root() -> Path:
    """引擎仓库根（进程内直连时把 <root>/src 加进 sys.path）。"""
    return _root_of("engine_repo", "NEO_ENGINE_LAB", DEFAULT_ENGINE_LAB, _engine_lab_candidates)[0]


def engine_lab_source() -> str:
    return _root_of("engine_repo", "NEO_ENGINE_LAB", DEFAULT_ENGINE_LAB, _engine_lab_candidates)[1]


def engine_src_root() -> Path:
    """引擎包目录：`<仓库根>/src`；随包形态（`<安装目录>/engine/src`）兜底。给 engine_link 用。"""
    src = engine_lab_root() / "src"
    if (src / "neolab").is_dir():
        return src
    packaged = install_root() / ENGINE_DIRNAME / "src"
    return packaged if (packaged / "neolab").is_dir() else src


def model_root() -> Path:
    return _root_of("model_root", "NEO_MODEL_ROOT", DEFAULT_MODEL_ROOT)[0]


def model_root_source() -> str:
    return _root_of("model_root", "NEO_MODEL_ROOT", DEFAULT_MODEL_ROOT)[1]


def cache_dir() -> Path:
    """可重生成的缓存根：引擎家族签名缓存落这里（换数据目录 = 缓存跟着走，不丢、不污染安装目录）。"""
    return data_dir() / CACHE_DIRNAME


def family_cache_path() -> Path:
    return cache_dir() / FAMILY_CACHE_NAME


def apply_engine_env() -> dict:
    """把生效根在 **import 引擎之前** 落进环境变量：引擎 `registry.py` 是 import 期读 env 的。

    launcher 与 engine_link 都调这一发（后台装配线程比事件循环快，晚一步就失效）。
    写完之后来源照旧报「设置键 / 探测 / 默认」—— 这一发只是搬运，不算用户钉了一层新的。
    """
    root = model_root()
    source = model_root_source()
    os.environ["NEO_MODEL_ROOT"] = str(root)
    os.environ["NEO_ENGINE_CACHE"] = str(family_cache_path())
    cache_dir().mkdir(parents=True, exist_ok=True)
    _APPLIED_SOURCES["model_root"] = source
    return {"model_root": os.environ["NEO_MODEL_ROOT"], "engine_cache": os.environ["NEO_ENGINE_CACHE"]}


def web_dist() -> Path:
    """前端构建产物：默认仓库内 web/dist，打包后可由环境变量指到随包目录。"""
    env = os.environ.get("NEO_STUDIO_WEB_DIST")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "web" / "dist"


def handoff_path() -> Path:
    return run_dir() / "desktop_handoff.json"


def config_path() -> Path:
    return configs_dir() / "studio_config.json"


def legacy_dirs() -> list:
    """锚点里的旧版 outputs / uploads：只在设置页告知，不自动搬（不替你挪文件）。"""
    out = []
    for name in ("outputs", "uploads"):
        p = anchor_dir() / name
        if p.is_dir() and p != out_root() and p != input_root():
            out.append({"name": name, "path": str(p), "entries": sum(1 for _ in p.iterdir())})
    return out


def load_config() -> dict:
    """读数据目录里的配置；首次迁移时从锚点继承旧设置（端口/主题/模型根不丢）。"""
    p = config_path()
    if p.is_file():
        return _read_json(p)
    if os.environ.get("NEO_STUDIO_DATA"):
        return {}   # 环境变量指定（测试/嵌入场景）：不碰锚点，保持干净
    legacy = _read_json(pointer_path())
    if not legacy:
        return {}
    # 旧版键位收敛：out_root / input_root 已被 data_dir 取代，继承时丢掉，不留死键
    legacy = {k: v for k, v in legacy.items() if k not in ("out_root", "input_root")}
    if not legacy:
        return {}
    try:
        _write_json(p, legacy)   # 旧设置落到新数据目录，锚点继续只当指针
    except OSError:
        pass
    return legacy


def save_config(patch: dict) -> dict:
    """合并落盘：只写给出的键，不整份覆盖。写完清缓存 —— 目录类改动立刻可查。

    数据目录被改时同步锚点指针：下次启动（以及安装目录变动后）都认这一条。
    """
    cfg = load_config()
    cfg.update({k: v for k, v in patch.items() if v is not None})
    if "data_dir" in patch:
        # 先落指针再清缓存：配置要跟着新数据目录走，不能留在旧目录
        _write_json(pointer_path(), {"data_dir": str(patch["data_dir"])})
        reset_path_cache()
    _write_json(config_path(), cfg)
    reset_path_cache()
    return cfg


def ensure_dirs() -> None:
    for sub in ("", CONFIGS_DIRNAME, LOGS_DIRNAME, RUN_DIRNAME, INPUT_DIRNAME, OUTPUT_DIRNAME,
                GALLERY_DIRNAME, PROMPTS_DIRNAME, SKILLS_DIRNAME,
                f"{RECIPES_DIRNAME}/custom", f"{RECIPES_DIRNAME}/presets", CANVAS_DIRNAME,
                CLOUD_DIRNAME, CACHE_DIRNAME, f"{POSE_DIRNAME}/{POSE_SCENES_DIRNAME}"):
        (data_dir() / sub).mkdir(parents=True, exist_ok=True)

