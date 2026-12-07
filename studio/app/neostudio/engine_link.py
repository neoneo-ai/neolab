"""引擎进程内直连：把引擎子树的 src（monorepo `engine/src`）加进 sys.path，构造 EngineAPI。

不静默降级：引擎装不起来（缺 torch / 缺仓库 / import 报错）时返回显式 detail，
由 service.py 在 /engine/* 上答 503 + 明细（engine_starting / engine_unavailable），绝不返回假的 ok。

窗口口径（参考端 studio_app.py 只等 /version 同一取向）：**端口先出、引擎后台装**。
`start_build` 立刻交回一颗 `starting` 态句柄 —— 服务据此先把 bind、握手与启动页端出来；
装配在后台线程逐段计时落进 `handle.stages`，「装到哪一步」这句话只出自这一份。
"""
import sys
import threading
import time
import traceback
from pathlib import Path

from neostudio import paths

STATE_STARTING = "starting"
STATE_READY = "ready"
STATE_FAILED = "failed"


class EngineHandle:
    """引擎装配句柄：state（starting/ready/failed）+ api + 失败明细 + 逐段耗时。

    装配线程只整份赋值 `api` / `unavailable` / `state`，读侧（aiohttp 事件循环）不加锁 ——
    GIL 下读到的要么是没装配完（api=None，state=starting），要么是完整的 EngineAPI，没有半份。
    """

    def __init__(self, api=None, unavailable=None, state: str | None = None):
        self.api = api
        self.unavailable = unavailable
        # 直建句柄（测试 / 自检）按「有什么就是什么态」：有 api 是 ready，有明细是 failed，
        # 两条都没有才是「装配中」—— 后台装配那一路由 start_build 显式起 starting。
        self.state = state or (
            STATE_READY if api is not None
            else STATE_FAILED if unavailable is not None
            else STATE_STARTING
        )
        self.stages: list[dict] = []
        self._t0 = time.perf_counter()

    @property
    def ready(self) -> bool:
        return self.api is not None

    @property
    def starting(self) -> bool:
        return self.state == STATE_STARTING

    def stage(self, phase: str, text: str) -> None:
        """记一段装配进度（ms 是相对装配起点的累计）。"""
        self.stages.append({
            "phase": phase,
            "text": text,
            "ms": int((time.perf_counter() - self._t0) * 1000),
        })

    def progress(self) -> dict:
        """启动进度面（/studio/startup/status 与 SSE 同源）。"""
        return {
            "state": self.state,
            "engine_ready": self.ready,
            "elapsed_ms": int((time.perf_counter() - self._t0) * 1000),
            "stage": self.stages[-1]["text"] if self.stages else "引擎装配中",
            "stages": list(self.stages),
            "engine_unavailable": self.unavailable,
        }


def _engine_src() -> str:
    """引擎源码目录：`<仓库根>/src`（仓库根按 环境变量 > 设置键 > 随包 > 同级 > 默认 解析）。"""
    return str(paths.engine_src_root())


def _build_into(handle: EngineHandle, device: str) -> EngineHandle:
    """装配全过程（同步/后台两条路共用同一份，进度明细因此逐字一致）。"""
    src = _engine_src()
    lab = paths.engine_lab_root()
    # 引擎 registry 是 import 期读 NEO_MODEL_ROOT 的：生效根必须在 import 之前落进环境变量
    paths.apply_engine_env()
    if not (Path(src) / "neolab").is_dir():
        handle.unavailable = {
            "code": "engine_repo_missing",
            "message": f"引擎仓库不存在：{lab}",
            "detail": f"引擎包目录应为 {src}（设置项「引擎仓库根」/ 环境变量 NEO_ENGINE_LAB）",
            "remedy": "在设置「引擎仓库根」填引擎子树根（其下有 src/neolab；monorepo 开发形态即 <neolab>/engine，默认自动探测），"
                      "保存后重启服务；便携版把 engine/src 放在 exe 同级即可自动认出",
        }
        handle.state = STATE_FAILED
        handle.stage("repo_missing", "引擎仓库缺失")
        return handle
    if src not in sys.path:
        sys.path.insert(0, src)
    handle.stage("deps", "正在装载引擎依赖（torch）")
    try:
        import torch  # noqa: F401  引擎依赖，缺了就是显式失败
        handle.stage("torch", f"引擎依赖就绪（torch {torch.__version__.split('+')[0]}）")
        from neolab.engine.api import EngineAPI
        handle.stage("api", "引擎模块就绪")
    except Exception as exc:  # 依赖缺失/版本不符：明细原样上报，不猜
        handle.unavailable = {
            "code": "engine_import_failed",
            "message": f"{type(exc).__name__}: {exc}",
            "detail": f"sys.path[0] = {src}；解释器 = {sys.executable}",
            "remedy": "换带引擎依赖的解释器：设置「引擎解释器」填该环境的 python.exe 绝对路径；"
                      f"给现解释器补依赖：pip install -e \"{lab}\"[gpu]（torch 按 CUDA 版本装，见 RUNTIME.md）",
            "trace": traceback.format_exc(limit=6),
        }
        handle.state = STATE_FAILED
        handle.stage("import_failed", "引擎依赖装载失败")
        return handle
    handle.stage("init", "正在初始化引擎")
    try:
        api = EngineAPI(device=device, out_root=str(paths.out_root()))
    except Exception as exc:
        handle.unavailable = {
            "code": "engine_init_failed",
            "message": f"{type(exc).__name__}: {exc}",
            "detail": f"模型根 = {paths.model_root()}（来源 {paths.model_root_source()}）；"
                      f"设备 = {device}",
            "remedy": "显存不足就先关占用 GPU 的程序（含本机 LLM 服务）后重试；模型根不对就在设置「模型根」"
                      "填权重库绝对路径；驱动 / CUDA 缺失见 RUNTIME.md 与 /studio/preflight 的红项",
            "trace": traceback.format_exc(limit=6),
        }
        handle.state = STATE_FAILED
        handle.stage("init_failed", "引擎初始化失败")
        return handle
    handle.api = api
    handle.state = STATE_READY
    handle.stage("ready", "引擎就绪")
    return handle


def _build_report(handle: EngineHandle, device: str) -> None:
    """后台装配的落点：装配完成（或失败）把这一发写进服务日志（壳的 logs/service.log）。"""
    _build_into(handle, device)
    ms = int((time.perf_counter() - handle._t0) * 1000)
    if handle.ready:
        print(f"[neo-studio] 引擎就绪 · {ms} ms · device={device}")
    else:
        info = handle.unavailable or {}
        print(f"[neo-studio] 引擎未就绪：{info.get('code')} · {info.get('message')}",
              file=sys.stderr)


def build(device: str = "cuda") -> EngineHandle:
    """同步装配：调用方等装配跑完（自检 / 脚本 / 测试用；桌面入口用 `start_build`）。"""
    return _build_into(EngineHandle(), device)


def start_build(device: str = "cuda") -> EngineHandle:
    """后台装配：立刻交回 `starting` 态句柄，端口与握手不等引擎（窗口先出）。"""
    handle = EngineHandle()
    handle.stage("spawn", "引擎装配已排队")
    threading.Thread(target=_build_report, args=(handle, device),
                     daemon=True, name="neo-engine-build").start()
    return handle


def engine_version() -> str:
    """引擎侧版本快照标识：monorepo 里最近一次碰到引擎子树的提交短哈希
    （子树限定，不跟其他子树的无关提交走），取不到就标 source。"""
    import subprocess

    lab = paths.engine_lab_root()
    try:
        out = subprocess.run(["git", "-C", str(lab), "log", "-1", "--format=%h", "--", "."],
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "source"
