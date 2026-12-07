"""桌面壳：Tauri 窗口 + pywebview 兜底 + 服务子进程 + 崩溃日志。

窗口层交给 Tauri 2（`desktop/tauri/`）：系统标题栏、无边框自绘标题栏、拖动、最大化/还原、
全屏、深浅主题色、窗口几何与启动参数全由 Rust 侧实现。pywebview 保留为兜底 —— 没有 Rust 工具链
的机器上照样出窗（`--engine pywebview`）。

三条口径：
1. 服务子进程用 `sys.executable` 起，端口由 OS 分配（`--port 0`），握手 token 走 stdout 行协议。
2. 窗口 URL 带一次性 `?neo_token=`：桌面壳是私有端口，握手凭据只在这一发交出去。
3. 崩溃日志落 `data/logs/`：`sys.excepthook` + `threading.excepthook` + 顶层 try/except 三处都写。
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

APP_NAME = "Neo Studio"
LOG_NAME = "desktop.log"
_DATA_FILES = ("config.json", "window.json", "pair.json", "cloud.json", "llm_config.json")
READY_TIMEOUT = 180.0
TAURI_BUILD_DIR = Path("desktop/tauri/target/release")
TAURI_BIN_NAMES = ("neo-studio.exe", "neo-studio", "NeoStudio.exe", "Neo Studio.exe")
TAURI_ARGS = ("--engine", "tauri")
PYWEBVIEW_ARGS = ("--engine", "pywebview")
IS_WINDOWS = os.name == "nt"


def _child_flags() -> int:
    """子进程标志：Windows 下不弹控制台窗口。

    pythonw 的 `CREATE_NO_WINDOW` 对**控制台子系统**的 python.exe 无效 —— 窗口照样弹，
    还抢走前台（启动时闪一下、焦点被夺）。控制台子系统要 `STARTUPINFO.wShowWindow = SW_HIDE`
    才不弹；GUI 子系统的 pythonw 用 `CREATE_NO_WINDOW`。按 `sys.executable` 挑哪一发有效。
    """
    if not IS_WINDOWS:
        return 0
    exe = Path(sys.executable).name.lower()
    return 0 if exe.startswith("pythonw") else subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP


def _startup_info() -> "subprocess.STARTUPINFO | None":
    """控制台子系统解释器的隐藏窗口路径：`wShowWindow = SW_HIDE`（1）。"""
    if not IS_WINDOWS:
        return None
    if Path(sys.executable).name.lower().startswith("pythonw"):
        return None
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = 0   # SW_HIDE
    return info


def _install_child_preamble() -> None:
    """Windows：给服务子进程装「原生控制台 C 崩溃 → 转 Python 异常」的哨兵。

    子进程里 `setpgrp` 与 `signal.SIGINT` 都不存在，哨兵装在 `sitecustomize.py` 里、由
    `PYTHONPATH` 带进去（`-c` 会被子进程自己的 `service.py` argparse 拒掉未知参数）。
    哨兵本体在 `neostudio/crashguard.py`，子进程自己把栈写进 `data/logs/`。
    """
    if not IS_WINDOWS:
        return
    root = Path(__file__).resolve().parent
    if str(root) not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(root)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])


def _preamble_args() -> list:
    """子进程要带的环境哨兵参数（Windows 专用，POSIX 空表）。"""
    return []


def _install_crash_guard() -> None:
    """主线程 / 工作线程 / 未处理异常 / 原生控制台崩溃，四条路都写日志。"""
    sys.excepthook = _log_uncaught
    threading.excepthook = lambda data: _log_uncaught(data.exc_type, data.exc_value, data.exc_traceback)
    if IS_WINDOWS:
        try:
            import faulthandler
            import signal

            faulthandler.enable()
            for sig in ("SIGSEGV", "SIGABRT", "SIGFPE", "SIGILL", "SIGINT"):
                number = getattr(signal, sig, None)
                if number is not None:
                    faulthandler.register(number, chain=False)
        except Exception:
            pass


def _log_uncaught(kind, value, tb) -> None:
    import traceback

    text = "".join(traceback.format_exception(kind, value, tb))
    print(text, file=sys.stderr, flush=True)
    _log(f"UNCAUGHT {kind.__name__}: {value}\n{text}")


def _install_parent_monitor() -> None:
    """父进程监视：父窗口没了就退出（子进程被独立启动时父 pid 是 None，不起作用）。"""
    if _parent_pid is None:
        return
    threading.Thread(target=_watch_parent, daemon=True).start()


def _watch_parent() -> None:
    while True:
        time.sleep(2.0)
        if not _process_alive(_parent_pid):
            _log(f"parent pid={_parent_pid} gone -> exit")
            os._exit(0)


def _process_alive(pid: int) -> bool:
    if IS_WINDOWS:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259   # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _spawn_service(host: str, port: int, data_dir: str, log) -> subprocess.Popen:
    """起服务子进程：`python -m neostudio.service --host … --port …`，stdout 逐行交回握手行。"""
    cmd = [sys.executable, "-m", "neostudio.service", "--host", host, "--port", str(port)]
    if data_dir:
        cmd += ["--data-dir", data_dir]
    _install_child_preamble()
    log(f"spawn: {Path(sys.executable).name} -m neostudio.service --host {host} --port {port}"
        + (f" --data-dir {data_dir}" if data_dir else ""))
    return subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parent),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True,
                            encoding="utf-8", errors="replace",
                            env=_child_env(), creationflags=_child_flags(),
                            startupinfo=_startup_info())


def _read_ready(stdout, log):
    """读 stdout 到 `NEO_READY`：握手 token 与真实端口只在这一行给，其余行原样进日志。"""
    deadline = time.monotonic() + READY_TIMEOUT
    while time.monotonic() < deadline:
        line = stdout.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            continue
        if line.startswith("NEO_READY "):
            try:
                payload = json.loads(line[len("NEO_READY "):])
            except json.JSONDecodeError as exc:
                log(f"NEO_READY 不是 JSON: {exc} :: {line[:120]}")
                return None
            log(f"NEO_READY {payload}")
            return payload
        log(f"service: {line}")
    log(f"NEO_READY 超时（{READY_TIMEOUT}s）")
    return None


def _window_size(cfg: dict) -> tuple:
    try:
        width = max(640, int(cfg.get("window_width", 1440)))
        height = max(420, int(cfg.get("window_height", 900)))
    except (TypeError, ValueError):
        width, height = 1440, 900
    return width, height


def _system_theme() -> str:
    """系统那一套深浅：Windows 读 HKCU\\...\\Themes\\Personalize 的 AppsUseLightTheme。
    读不到（非 Windows、组策略没这一枚、注册表被挡）一律落回深色 —— 与页面基准色同一口径。"""
    if os.name != "nt":
        return "dark"
    try:
        import winreg

        with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        return "light" if int(value) != 0 else "dark"
    except (OSError, ValueError, TypeError):
        return "dark"


def _window_flags(cfg: dict) -> tuple:
    """无边框与深浅：无边框是默认（老配置里没有这一键）。深浅 auto 在这里落值 —— 窗口底色建窗之前就要定，
    壳（Rust / pywebview）只吃落好的 dark/light，两边都不必再认 auto。"""
    frameless = bool(cfg.get("frameless", True))
    theme = cfg.get("theme")
    if theme == "auto":
        return frameless, _system_theme()
    return frameless, (theme if theme in ("dark", "light") else "dark")


def _tauri_binary() -> Path | None:
    """Tauri 二进制在哪：`desktop/tauri/target/release/` 下那四个名字逐个试。"""
    for name in TAURI_BIN_NAMES:
        candidate = TAURI_BUILD_DIR / name
        if candidate.is_file():
            return candidate
    return None


def _tauri_args(cfg: dict) -> list:
    """启动参数交命令行：Rust 侧 `clap` 解析，`NEO_*` 环境变量在 Windows 上会被继承链吃掉。"""
    width, height = _window_size(cfg)
    frameless, theme = _window_flags(cfg)
    args = ["--width", str(width), "--height", str(height),
            "--app-name", APP_NAME, "--theme", theme]
    args.append("--frameless" if frameless else "--decorations")
    return args


def _run_tauri(url: str, cfg: dict, proc: subprocess.Popen, log) -> int:
    """把窗口交给 Tauri：URL 走环境变量，窗口参数走命令行；子进程退出码原样交回。"""
    binary = _tauri_binary()
    if binary is None:
        log(f"tauri binary not found under {TAURI_BUILD_DIR} (cargo build --release)")
        return 127
    env = dict(os.environ)
    env["NEO_URL"] = url
    env["NEO_TITLE"] = APP_NAME
    env["NEO_BACKEND_PID"] = str(proc.pid)
    env["NEO_DATA_ROOT"] = str(cfg.get("data_root") or "")
    args = [str(binary), *_tauri_args(cfg)]
    log(f"tauri: {binary} frameless={env['NEO_FRAMELESS']} theme={env['NEO_THEME']}")
    try:
        win = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=_child_flags(), startupinfo=_startup_info())
    except OSError as exc:
        log(f"tauri spawn failed: {exc}")
        return 127
    try:
        return win.wait()
    except KeyboardInterrupt:
        return 0


def _run_pywebview(url: str, cfg: dict, log) -> int:
    """pywebview 兜底：没有 Rust 工具链的机器照样出窗（窗口层是 pywebview 自己的）。"""
    import webview

    width, height = _window_size(cfg)
    frameless, theme = _window_flags(cfg)
    log(f"pywebview frameless={frameless} theme={theme}")
    _window = webview.create_window(
        APP_NAME, url, width=width, height=height, resizable=True,
        text_select=True, frameless=frameless, background="#0b0d12")
    webview.start(lambda: log("pywebview window closed"), debug=False)
    return 0




def _open_log(data_dir: str) -> Path:
    """日志落在数据目录的 `logs/` 下：数据目录就是用户要打包带走的那一份。"""
    root = Path(data_dir) if data_dir else Path(__file__).resolve().parent / "data"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / LOG_NAME
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== {stamp} pid={os.getpid()} argv={sys.argv[1:]} =====\n")
    return path


def _make_logger(path: Path):
    """行级刷盘：崩在写日志那一发上时，最后几行不能留在缓冲区里。"""
    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass
        try:
            print(line, flush=True)
        except Exception:
            pass
    return log


def _log(message: str) -> None:
    """给 `_install_crash_guard` 用的那一条：日志文件还没开出来时的兜底。"""
    try:
        print(message, flush=True)
    except Exception:
        pass


def _close_log() -> None:
    return None


def _load_config() -> dict:
    """桌面配置：`data/configs/config.json`（数据目录里），环境变量 NEO_DATA_DIR 优先。"""
    data_dir = os.environ.get("NEO_DATA_DIR", "").strip()
    install_root = Path(__file__).resolve().parent
    root = Path(data_dir) if data_dir else install_root / "data"
    path = root / "configs" / "config.json"
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        cfg = {}
    cfg["data_root"] = str(root)
    cfg["config_path"] = str(path)
    return cfg


def _save_config(cfg: dict) -> None:
    """只落窗口几何：端口与监听归服务层（`neostudio/paths.py`），桌面壳不抢那一格。"""
    path = Path(cfg["config_path"])
    payload = {"window_width": int(cfg.get("window_width", 1440)),
               "window_height": int(cfg.get("window_height", 900)),
               "frameless": bool(cfg.get("frameless", True)),
               "theme": cfg.get("theme", "dark")}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def _data_files(cfg: dict) -> list:
    """数据目录里那几份配置：迁移数据目录时要一起带走，新目录没有就从旧目录复制。"""
    old_root = Path(cfg["data_root"]) / "configs"
    return [(old_root / name) for name in _DATA_FILES]


def _data_root(cfg: dict) -> str:
    """数据目录：`NEO_DATA_DIR` 优先，其次 `config.json` 里的 `data_dir`，都没有就是安装目录下的 `data/`。

    与 `neostudio/paths.py` 同一优先级（环境变量 → 配置 → 安装目录默认）—— 两边各读一套，
    桌面壳就会把窗口指到 A 目录、服务把数据写在 B 目录。
    """
    env = os.environ.get("NEO_DATA_DIR", "").strip()
    if env:
        return str(Path(env))
    cfg_dir = str(cfg.get("data_dir") or "").strip()
    if cfg_dir:
        return str(Path(cfg_dir))
    return str(Path(cfg["data_root"]))


def _probe_data_root(cfg: dict, log) -> str:
    """数据目录定稿：建不出来就退回安装目录下的 `data/`，绝不让服务起不来。

    配置里那条路径可以是网络盘、移动盘、已经拔掉的盘。`paths.py` 在服务侧有同一道回落，
    桌面壳这一发要提前落定 —— 窗口与日志都按这一条写，回落了就在日志里写明回落原因。
    """
    want = _data_root(cfg)
    probe = Path(want) / "configs"
    try:
        probe.mkdir(parents=True, exist_ok=True)
        probe.chmod(0o755)
        return want
    except OSError as exc:
        fallback = str(Path(cfg["data_root"]))
        log(f"data dir unwritable: {want} ({exc}) -> fallback {fallback}")
        try:
            Path(fallback, "configs").mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return fallback


def _open_window(url: str, cfg: dict, engine: str, proc: subprocess.Popen, log) -> int:
    if engine == "tauri":
        return _run_tauri(url, cfg, proc, log)
    try:
        return _run_pywebview(url, cfg, log)
    except ImportError as exc:
        if engine != "pywebview":
            log(f"engine {engine} not available: {exc}")
            return 127
        log(f"pywebview import failed: {exc}")
        return 127


def _run(args, log) -> int:
    proc = _spawn_service(args.host, args.port, args.data_dir, log)
    ready = _read_ready(proc.stdout, log)
    if ready is None:
        proc.terminate()
        log("service not ready -> exit")
        return 1
    url = f"http://{ready['host']}:{ready['port']}/?neo_token={ready['token']}"
    cfg = _load_config()
    cfg["data_root"] = args.data_dir
    log(f"url: {url}")
    code = _open_window(url, cfg, args.engine, proc, log)
    proc.terminate()
    return code


def main() -> int:
    parser = argparse.ArgumentParser(prog="neo-studio-desktop")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--engine", choices=("tauri", "pywebview"), default="tauri")
    parser.add_argument("--parent-pid", type=int, default=None)
    args = parser.parse_args()

    global _parent_pid
    _parent_pid = args.parent_pid
    _install_crash_guard()
    _install_parent_monitor()
    log_path = _open_log(args.data_dir)
    log = _make_logger(log_path)
    log(f"start argv={sys.argv[1:]} exe={sys.executable}")
    try:
        return _run(args, log)
    except Exception as exc:
        _log(f"RUN FAILED: {exc}")
        return 1
    finally:
        _close_log()


if __name__ == "__main__":
    sys.exit(main())
