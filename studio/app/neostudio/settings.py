"""设置读写（M3 设置页）：数据目录 / 模型根 / 端口 / 局域网监听 / 主题与语言。

只认白名单键，值做校验后合并落盘 —— 不整份覆盖，也不接受任意键写入。
输入 / 输出 / 日志 / 配置都在数据目录里，设置里就一个目录旋钮；留空 = 回到安装目录默认。
"""
from pathlib import Path

from neostudio import paths

EDITABLE = ("model_root", "data_dir", "engine_repo", "python", "port",
            "listen", "listen_host", "theme", "language", "frameless")
LISTEN_MODES = {"loopback", "lan"}
# auto 只是「选了哪一档」，不是生效值：深浅由读的一方落（前端 matchMedia、桌面壳读系统注册表）。
THEMES = {"dark", "light", "auto"}
LANGUAGES = {"zh-CN", "en"}
DIR_KEYS = ("data_dir",)
# 根类设置：填了就要真实存在，解析链（paths._resolve_root）才会认这一格。
ROOT_KEYS = ("model_root", "engine_repo")
# 改了要重启才生效的那些：设置页据此提示「重启生效」，不假装当场生效。
RESTART_KEYS = ("data_dir", "model_root", "engine_repo", "python", "port", "listen")


class SettingError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def _normalized(key: str, value) -> str:
    """重启比对的口径：空 / None / 端口字符串都归一成可逐字比较的串。"""
    if key == "port":
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return str(paths.DEFAULT_PORT)
    return str(value if value is not None else "").strip()


def _restart_required(cfg: dict, boot: dict | None) -> list:
    """与启动时那份快照比：哪几格改了就是哪几格要重启（快照缺失 = 自检/嵌入式，不报）。"""
    if not boot:
        return []
    return [key for key in RESTART_KEYS if _normalized(key, cfg.get(key)) != _normalized(key, boot.get(key))]


def current(boot: dict | None = None) -> dict:
    """当前生效值：环境变量 / 设置键 / 探测 / 默认逐条给出，回落原因原样带上。

    `*_source` 是「这一格现在是靠哪一层生效的」（env/config/packaged/probe/default）：
    从 0 起步的机器必须看得见默认兜底，不然「引擎仓库根 = F: 盘那条」看起来像自己钉过的。
    """
    cfg = paths.load_config()
    return {
        "model_root": str(paths.model_root()),
        "model_root_source": paths.model_root_source(),
        "data_dir": str(paths.data_dir()),
        "data_dir_note": paths.data_dir_note(),
        "install_root": str(paths.install_root()),
        "anchor_dir": str(paths.anchor_dir()),
        "input_root": str(paths.input_root()),
        "out_root": str(paths.out_root()),
        "logs_dir": str(paths.logs_dir()),
        "configs_dir": str(paths.configs_dir()),
        "cache_dir": str(paths.cache_dir()),
        "config_data_dir": str(cfg.get("data_dir") or ""),
        "legacy_dirs": paths.legacy_dirs(),
        "engine_repo": str(paths.engine_lab_root()),
        "engine_repo_source": paths.engine_lab_source(),
        "engine_src": str(paths.engine_src_root()),
        "engine_src_ready": (Path(paths.engine_src_root()) / "neolab").is_dir(),
        "port": int(cfg.get("port", paths.DEFAULT_PORT)),
        "listen": cfg.get("listen", "loopback"),
        "listen_host": cfg.get("listen_host", "127.0.0.1"),
        "theme": cfg.get("theme", "dark"),
        "language": cfg.get("language", "zh-CN"),
        "python": cfg.get("python", ""),
        # 无边框开关：桌面壳建窗时读同一个键（缺键 = 无边框，与老配置口径一致）。
        "frameless": bool(cfg.get("frameless", True)),
        "editable": list(EDITABLE),
        "restart_keys": list(RESTART_KEYS),
        "restart_required": _restart_required(cfg, boot),
    }


def boot_snapshot(cfg: dict) -> dict:
    """启动时那一份「要重启才生效」的快照：设置页拿它逐格比对，说清哪几格还没生效。"""
    return {key: _normalized(key, cfg.get(key)) for key in RESTART_KEYS}


def update(patch: dict) -> dict:
    if not isinstance(patch, dict):
        raise SettingError("settings_body_invalid", "设置请求体必须是对象")
    unknown = sorted(k for k in patch if k not in EDITABLE)
    if unknown:
        # 与引擎「未知字段显式拒绝」同口径，不静默吞掉。
        raise SettingError("settings_field_unknown", f"不支持的设置项：{', '.join(unknown)}")
    clean = {}
    for key, value in patch.items():
        if value is None:
            continue
        if key == "port":
            try:
                port = int(value)
            except (TypeError, ValueError):
                raise SettingError("settings_port_invalid", f"端口不是整数：{value}")
            if not 1024 <= port <= 65535:
                raise SettingError("settings_port_invalid", f"端口越界：{port}")
            clean[key] = port
        elif key == "listen":
            if value not in LISTEN_MODES:
                raise SettingError("settings_listen_invalid", f"监听模式不认识：{value}")
            clean[key] = value
        elif key == "theme":
            if value not in THEMES:
                raise SettingError("settings_theme_invalid", f"主题不认识：{value}")
            clean[key] = value
        elif key == "language":
            if value not in LANGUAGES:
                raise SettingError("settings_language_invalid", f"语言不认识：{value}")
            clean[key] = value
        elif key == "frameless":
            # 只认布尔：桌面壳拿它决定 set_decorations，字符串 "false" 在那边是真。
            if not isinstance(value, bool):
                raise SettingError("settings_frameless_invalid",
                                   f"无边框开关必须是布尔：{value}")
            clean[key] = value
        elif key in DIR_KEYS:
            text = str(value).strip()
            if text:
                p = Path(text)
                if not p.is_absolute():
                    raise SettingError("settings_path_not_absolute",
                                       f"目录必须是绝对路径：{text}")
                if not paths.writable(p):
                    # 显式指定的目录不静默回落：建不了就当场说清楚
                    raise SettingError("settings_path_unwritable",
                                       f"目录建不出来也写不了：{text}")
            clean[key] = text   # 空串 = 清掉覆盖，回到安装目录默认
        elif key in ROOT_KEYS:
            text = str(value).strip()
            if text:
                p = Path(text)
                if not p.is_absolute():
                    raise SettingError("settings_path_not_absolute",
                                       f"根目录必须是绝对路径：{text}")
                if key == "engine_repo":
                    # 认这一格的唯一意义是「下面真的有引擎包」：填错目录比不填更坑（装配线程才炸）
                    if not (p / "src" / "neolab").is_dir():
                        raise SettingError("settings_engine_repo_invalid",
                                           f"引擎仓库根下没有 src/neolab：{text}")
                elif not paths.writable(p):
                    # 口径：绝对路径 + 建得出来写得动才算数（writable() 顺手 mkdir）。
                    # 不存在的根因此是「当场建出来并生效」，不是静默吞掉；只读位置 / 不存在的盘 /
                    # 父级是文件这类填法一律 400 说清楚。
                    raise SettingError("settings_path_unwritable",
                                       f"模型根建不出来也写不了：{text}")
            clean[key] = text   # 空串 = 清掉覆盖，回到探测 / 默认
        elif key == "python":
            text = str(value).strip()
            if text and not Path(text).is_file():
                raise SettingError("settings_python_missing",
                                   f"解释器不是存在的文件：{text}"
                                   "（填某个环境的 python.exe 绝对路径；留空 = 用壳的探测链）")
            clean[key] = text
        elif key == "listen_host":
            clean[key] = str(value).strip()
        else:  # 白名单内但未做校验：显式拒绝，不静默接受
            raise SettingError("settings_field_unhandled", f"设置项未实现校验：{key}")
    return paths.save_config(clean)
