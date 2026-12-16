"""GPU 显存窗口：跑 GPU 任务前把显存腾出来，跑完必把 LLM 恢复回去（Strata/Basalt 控制口 8080）。
使用前提：
    Strata/Basalt占用大量GPU，若GPU本身空闲直接执行，不需要改脚本封装
规则：（必须严格遵守）
    脚本封装的命令执行过程中，GPU窗口期间，不能做任何其他事情，包括更新文档，查看日志等,都会导致Strata/Basalt重新load，占用GPU，必须暂停会话直到窗口结束

用法：
  python scripts/harness/gpu_window.py -- python scripts/harness/m6_engine_smoke.py --family=krea2 --size=576x576 --steps=8
  python scripts/harness/gpu_window.py --perf -- python scripts/harness/m6_engine_smoke.py --family=krea2 --size=1024x1024 --steps=20 --lora=...
  python scripts/harness/gpu_window.py --dry-run -- python scripts/harness/lokr_gpu_check.py

窗口模式（--mode）：
  auto    默认 = 全卸载（/unload -> 任务 -> /load）。弹性（--mode=elastic）只显式要它：它会把 expert cache
          压到 1 GiB 级、窗口期 LLM 常驻留卡上。Strata 弹性是 opt-in 启动参数（--vram-elastic /
          配置 vram_elastic=true），不是引擎极限：未带弹性启动的引擎对 POST /v1/vram 返回 400
          （"VRAM needs an engine started with --vram-elastic"）→ 能力探测标 reserve=unsupported，
          显式回落全卸载（落码 reserve_unsupported_fell_back，报告 + stderr，不静默不硬失败）。
          实测 2026-12-16（engine 0.1.79，带 --vram-elastic 启动）：同一引擎回 200，弹性全程可用——
          缩 2.08s（cache 12420→1536 MiB，slots 6235→772，nvidia-smi used −10.7 GiB 且窗口期稳定）、
          收回 2.57s；探测自动标 supported，零改码（全卸载/载回对照 32.4s，弹性约 7×快）。
  elastic 显式要弹性：POST /v1/vram {"reserve_mib": N}，秒级归还/收回。
          （/metrics 的 engine.* 带 vram_elastic / vram_free_mib / expert_cache_mib，2026-12-16 实测在；
          恢复验证仍以 POST /v1/vram 响应 body 为准。）
          拒绝（400）或不够（引擎地板低于 reserve）→ 显式回落 unload，不 die。
  unload  全卸载：POST /unload -> 任务 -> 恢复（干净卡；Strata 会话自动载回，恢复不主动 /load）。
  off     不动 LLM（卡本来就空时用）。
  --perf  性能测量档：强制 unload（与 --mode=unload 同路）。弹性会把 expert cache 压成小段、残留分配污染显存账与步时，
          性能数字必须在干净卡上测；--perf 与 --mode=elastic 同时给 = 直接报错。

provider（--provider=strata|lmstudio|ollama|auto|none，默认 auto）：
  本地 LLM 侧泛化——窗口逻辑不再硬编码 Strata，经 scripts/harness/llm_providers.py 的适配器契约
  （probe/unload/load/reserve/capabilities/watch）协调任一本地 LLM。provider 名住 harness（R8 豁免
  scripts/），引擎核心不见 provider 名。
  auto    探已知口（strata:8080 / lmstudio:1234 / ollama:11434）取响应的一个；
          多个同时响 = 显式拒（provider_ambiguous，要用户 --provider 点名，不静默选）；
          全不应 = provider_unavailable。
  none    不协调任何 LLM：不开任何卸载口、不恢复（mode 强制 off，落 mode_note）；窗口门禁/监视照跑。
  能力探测是承重设计：reserve() 在不支持弹性的引擎上回 unsupported，调用方显式回落卸载（落码），
  绝不静默降级；未来引擎若支持弹性 → 探测自动启用，零改码（tests/test_llm_providers.py 钉住该性质）。
  控制面（2026-12-15 实测）：Strata REST :8080（Bearer key）；LM Studio REST :1234 只推理，
  控制面 = lms CLI（load/unload/ps）；Ollama REST :11434 + ollama stop CLI（无 REST 卸载口）。

Strata 控制口契约（读 serve/server.py 实测，别再摸；经 llm_providers.StrataProvider 调用）：
  GET  /metrics         -> {engine:{...}, live:{state, queued}, hardware:{gpu_mem_used, gpu_mem_total}}
                          （engine 0.1.79 实测 2026-12-16：engine.* 带 vram_free_mib /
                            expert_cache_mib / vram_elastic；恢复验证仍以 /v1/vram 响应 body 为准，
                            /metrics 字段只作状态参考）
  POST /v1/vram         {"reserve_mib": N|null, "device": null} -> {"status":"ok", vram_free_mib, expert_cache_mib, expert_slots}
                          null = 回到启动时的预留（恢复就用这个，不回填测量值）；
                          模型未载 -> 200 {"status":"not loaded"}（预留顺延到装载时）；
                          引擎未带 --vram-elastic 启动 -> 400（"VRAM needs an engine started with
                          --vram-elastic"；opt-in，不是极限——带弹性启动的同一引擎回 200，实测
                          2026-12-16）。启动期 --vram-reserve-mib 是另一条杠杆
                          （引擎在 sizing 前扣减），与运行期 /v1/vram 不同——实测 256K 上下文下兑现、
                          1M 上下文下被运行期分配顶穿（见 reports/llm_providers/）。
  POST /unload[?wait=s] -> 200 {"status":"unloaded"|"not loaded"|"unsupported"} / 409 {"status":"busy"}
  POST /load            -> 200 {"status":"loaded"} / 503 {"error":...} + Retry-After（显存不够 / 引擎在起）
  三条控制口都要 Authorization: Bearer <key> + Content-Type: application/json + 带 body，
  且请求不能带 Origin 头（_own_page：无 Origin 视作非浏览器 -> 放行）。urllib 默认不发 Origin。
  key 取 --api-key= > env STRATA_API_KEY > 扫 %LOCALAPPDATA%\\Strata\\launch\\*.json 里 port 匹配的 api_key
  （find_api_key 住 llm_providers.py，StrataProvider 内部解析，key_source 落报告）。

门禁口径：只认 torch.cuda.mem_get_info（与引擎 probe_vram 实时显存账同源）。
  nvidia-smi 在 Windows 上虚高（本机实测：nvidia-smi 报 1369 MiB free，引擎 /engine/health 报 21767 MiB free），
  所以 nvidia-smi 的数只进报告作附注，绝不当开跑判据。

安全口径：恢复在 finally 里做，任务失败也要把 LLM 载回去；恢复失败 = 非零退出 + 打印监控页链接。
  --keep-down 连跑多轮时跳过恢复（最后一轮自己恢复）。

本机实测的两条窗口污染路径（M21 实测，写死在这）：
  1. `/unload` 只把**显存**还给卡，不还**物理内存** —— 卸载后 Strata 进程 WorkingSet 仍 50+ GB，
     可用内存掉到 1 GB 级。6.5 GB 的模型装载因此被 page cache 饥饿拖成十几分钟（实测 13.8 s -> 829 s）。
     → 用 `--settle-ram-gb=N` 等它还出来、`--min-free-ram-gb=N` 等不到就别开跑（report 落
     `ram_at_window` / `ram_after_settle` / `top_ws_at_window` / `window_watch`）。
  2. 窗口期间 Strata/basalt 会自己把模型搬回卡上（实测跑到一半 nvidia-smi used 从 ~14 GB 跳到 ~18 GB，
     基准腿卡在显存挤压里 3 分钟不前进，读盘量 0、CPU 不涨）。
     → **窗口期只跑本地脚本**：不要在 Strata 的界面/会话里操作。工具会监拍并在 report 落
     `window_dirty=True`（脏线 = 卡总量 - min_free_mib + 2000 MiB 余量；要按本腿预算卡就显式给
`--dirty-above-mib`），脏窗口的数字作废。
  3. 多腿要共用一个窗口：`--cmd="..."` 可重复，主任务（`--` 之后）跑完接着按序跑每条 `--cmd`，
     **恢复只在全部腿之后做一次**。恢复夹在腿中间 = 把 LLM 的几十 GB host 内存压在下一条腿上。
  4. `--hold-down`：按住 LLM 不许自己回卡。实测卸载后 10 s 起它自己开始重新加载、50 s 吃满，
     窗口期监视轮询 `/metrics`，看到 `live.state` 进 busy 态或 `engine.vram_free_mib` 掉回阈值以下
     就再发一次 `/unload`，次数与明细落 report 的 `hold_down`。

性能口径（实测，别再踩）：
  - 同进程里 `--baseline` 的对照腿跑在 LoRA 腿之后，会吃「会话整卸整装 + 分配器峰值之后」的代价，
    步时差不能当 LoRA 开销读（本机实测：LoRA 腿 0.696 s/步、同进程对照腿 1.83 s/步，方向都是反的）。
    要测 LoRA 开销就开两条独立进程各测一次：`--keep-down` 连着跑 A（带 LoRA）与 B（不带），最后一轮恢复。
  - 弹性窗口会把 expert cache 压到 1 GiB 级并把 Strata 的常驻留在卡上（实测 13068 -> 1024 MiB；窗口期间
    nvidia-smi 只报 14032 MiB free，全卸载窗口报 22311 MiB free）。这是性能档的负担，不算功能验证档的门禁，
    性能数字只在 --perf 窗口里取。POST /v1/vram 回 400 = 引擎未带 --vram-elastic 启动（opt-in 启动
    参数，不是能力极限）；实测 2026-12-16 带弹性：200 ok，缩 2.08s / 收回 2.57s，nvidia-smi used
    23211→12524→23419（NVML 整卡口径；WDDM 下跨进程 torch cudaMemGetInfo 会低报释放，见
    llm_providers.py 文档串）。auto 仍默认全卸载；弹性恢复仍按响应 body 验证。
  - 恢复代价实测：弹性收回 5.1 s；全卸载 `/load` 0.01 s 就回 `loaded` 是**假快** —— expert cache 填回要
    145 s（`reports/gpu_window_restore.json`：cache 6548 -> 12960 MiB，`restore_seconds=145.01`，
    `vram_free_mib_after=2116`）。
    - 弹性恢复门 = POST /v1/vram {null} 200 **且** expert_cache_mib ≥ 60% ×「开窗时 POST body 的 expert_cache_full_mib」。
      没填回就判失败（rc=3）：热身期间跑下一个任务会和它抢显存（实测步时 1.0 -> 10~24 s/步）。
      缺 full_mib（无法验证）时标注 cache_gate=unavailable：/v1/vram 200 仍算恢复成功，但明确不当缓存在的证据。
    - 全卸载恢复门 = /load 200 **且**（有基线时）expert cache 填回窗口前的 ≥60%；新 schema 下基线缺失，
      标注 cache_gate=unavailable（不静默通过，但不因此硬失败）。
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from llm_providers import (  # sibling harness module; scripts/ is R8-exempt
    CODE_RESERVE_INSUFFICIENT_FELL_BACK,
    CODE_RESERVE_UNSUPPORTED_FELL_BACK,
    DEFAULT_LMSTUDIO,
    DEFAULT_OLLAMA,
    DEFAULT_STRATA,
    PROVIDERS,
    ProviderError,
    http_json,
    resolve_provider,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports" / "gpu_window.json"
MONITOR_PAGE = "http://127.0.0.1:8080/#monitor"
DEFAULT_ENGINE = "http://127.0.0.1:8765"
MODES = ("auto", "elastic", "unload", "off")
FLAGS = ("keep-down", "perf", "allow-dirty", "engine-session-unload", "dry-run", "hold-down")
INTS = ("reserve-mib", "min-free-mib", "window-timeout-s", "restore-timeout-s", "poll-s",
        "settle-ram-gb", "min-free-ram-gb", "dirty-above-mib")
STRINGS = ("mode", "strata", "engine", "api-key", "report",
           "provider", "lmstudio", "ollama")
LISTS = ("cmd",)


def die(msg):
    print(f"[window] FAIL {msg}", flush=True)
    sys.exit(2)


def parse_args(argv):
    opts = {"mode": "auto", "strata": DEFAULT_STRATA, "engine": DEFAULT_ENGINE, "api_key": "",
            "provider": "auto", "lmstudio": DEFAULT_LMSTUDIO, "ollama": DEFAULT_OLLAMA,
            "reserve_mib": 20000, "min_free_mib": 18000, "poll_s": 2.0, "window_timeout_s": 180.0,
            "restore_timeout_s": 300.0, "keep_down": False, "perf": False, "allow_dirty": False,
            "engine_session_unload": False, "dry_run": False, "report": str(REPORT),
            "settle_ram_gb": 0.0, "min_free_ram_gb": 0.0, "hold_down": False,
            "dirty_above_mib": 0.0, "cmds": []}
    # `--` 之后整段是任务命令，窗口参数只吃 `--` 之前的 --key=value
    split = argv.index("--") if "--" in argv else len(argv)
    left, task = argv[:split], argv[split + 1:]
    for a in left:
        if not a.startswith("--"):
            die(f"window args must be --key=value (task command comes after `--`): {a}")
        k, _, v = a[2:].partition("=")
        if k in FLAGS:
            opts[k.replace("-", "_")] = True
        elif k in INTS:
            opts[k.replace("-", "_")] = float(v)
        elif k in STRINGS:
            opts[k.replace("-", "_")] = v
        elif k in LISTS:
            # 可重复的 --cmd="..."：同一个窗口里按顺序跑的后续本地命令（多腿共用一个窗口，
            # 恢复只在最后一腿之后做一次 —— 恢复夹在腿中间会把 LLM 的 host 内存压进测量里）
            opts["cmds"].append(v)
        else:
            die(f"unknown window arg: --{k}")
    if opts["mode"] not in MODES:
        die(f"--mode accepts only {MODES}")
    if opts["provider"] not in PROVIDERS:
        die(f"--provider accepts only {list(PROVIDERS)}")
    if opts["perf"] and opts["mode"] == "elastic":
        die("--perf cannot combine with --mode=elastic: elasticity pollutes perf measurement (drop --perf if you need elasticity)")
    if opts["perf"]:
        opts["mode"] = "unload"
    if not task and not opts["dry_run"]:
        die("task command required after `--` (omittable with --dry-run)")
    return opts, task


def free_vram_mib():
    """门禁用的空闲显存：torch.cuda.mem_get_info（引擎 probe_vram 读的同一条）。"""
    try:
        import torch
    except Exception:  # noqa: BLE001 - 取证口：没装 torch 就给 None，不为读数把窗口起不来
        return None
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.mem_get_info()[0] // 2**20)


def nvidia_smi_free_mib():
    """附注用（Windows 上虚高，绝不当判据）：nvidia-smi 的 memory.free。"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [l.strip() for l in out.splitlines() if l.strip().isdigit()]
    return int(lines[0]) if lines else None


def engine_session_unload(base, timeout=120):
    """引擎侧卸会话（性能档要冷装载：会话缓存复用会把第二发做快）。引擎口无鉴权。"""
    return http_json(base, "/engine/session/unload", "", {}, timeout=timeout)


def ram_status_gb():
    """host 内存实况（GlobalMemoryStatusEx）：/unload 只把显存还给卡，物理内存是 Strata 进程自己占的
    —— 本机实测卸完 LLM 后进程仍占 50+ GB、可用内存掉到 1 GB 以内。取不到给 None。"""
    try:
        import ctypes

        class _Stat(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _Stat()
        st.dwLength = ctypes.sizeof(_Stat)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        g = 2 ** 30
        return {"avail_phys_gb": round(st.ullAvailPhys / g, 2),
                "total_phys_gb": round(st.ullTotalPhys / g, 2),
                "avail_pagefile_gb": round(st.ullAvailPageFile / g, 2),
                "committed_gb": round((st.ullTotalPageFile - st.ullAvailPageFile) / g, 2),
                "load_percent": int(st.dwMemoryLoad)}
    except Exception:  # noqa: BLE001 - 观测口取不到给 None，绝不为取数把窗口跑断
        return None


def top_ws_procs(limit=6):
    """窗口取证：谁占着物理内存（WorkingSet，GB）。取不到给 []。"""
    ps = ("Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First "
          f"{int(limit)} ProcessName,Id,WorkingSet64 | ConvertTo-Csv | Select-Object -Skip 1")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],  # noqa: PLW1510 - 取证口，失败给 []
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip().strip('"') for p in line.split('","')]
        if len(parts) == 3 and parts[2].isdigit():
            rows.append({"name": parts[0], "pid": int(parts[1]),
                         "ws_gb": round(int(parts[2]) / 2**30, 2)})
    return rows


def nvidia_smi_total_mib():
    """脏线要落在真实卡量上：nvidia-smi 的 memory.total（取不到给 None，此时不设绊线）。"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],  # noqa: PLW1510
                             capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [l.strip() for l in out.splitlines() if l.strip().isdigit()]
    return int(lines[0]) if lines else None


def nvidia_smi_used_mib():
    """窗口期监拍：nvidia-smi 的 memory.used（Windows 上 free 虚高，这里只当「有人把模型搬回卡上」的绊线）。"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],  # noqa: PLW1510
                             capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [l.strip() for l in out.splitlines() if l.strip().isdigit()]
    return int(lines[0]) if lines else None


class HoldDown:
    """按住 LLM 不许自己回卡：本机实测 `POST /unload` 之后 ~10 s 起 Strata 自己重新加载，
    50 s 内吃回 72.79 GB WorkingSet / 19 GB 显存（`reports/perf/_unload_ram.log`）。
    窗口期间只要它回来，腿就跑在脏环境里 —— 这里轮询 provider 适配器的 watch()
    （Strata = /metrics 的 live.state + engine.vram_free_mib；Ollama = /api/ps；
    LM Studio = lms ps），看到它开始加载 / 显存被吃回 / 模型回到卡上就再卸一次。"""

    def __init__(self, adapter, min_free_mib, poll_s=2.0):
        self.adapter = adapter
        self.min_free_mib = min_free_mib
        self.poll_s = poll_s
        self._stop = threading.Event()
        self._thread = None
        self.events = []

    def _loop(self):
        while not self._stop.is_set():
            try:
                w = self.adapter.watch()
            except Exception as e:  # noqa: BLE001 - 取证口：watch 失败不拖垮窗口，下一轮再试
                w = {}
                err = f"{type(e).__name__}: {e}"
            else:
                err = None
            state = w.get("state")
            free = w.get("vram_free_mib")
            needs = ((free is not None and free < self.min_free_mib)
                     or w.get("busy") or w.get("on_card"))
            if err:
                needs = True          # 看不到 = 当脏处理（宁多卸一次，不放腿进脏环境）
            if needs:
                t0 = time.perf_counter()
                res = self.adapter.unload(wait_s=5, timeout=90)
                body = res.get("body") or {}
                detail = res["status"] or body.get("error")
                self.events.append({"t": time.strftime("%H:%M:%S"), "state": state,
                                    "vram_free_mib": free, "unload_status": res["code"],
                                    "unload_body": detail, "error": err,
                                    "seconds": round(time.perf_counter() - t0, 2)})
                print(f"[window] hold-down: state={state} vram_free={free}MiB -> re-unload "
                      f"{res['code']} {detail}" + (f" (watch err {err})" if err else ""), flush=True)
            self._stop.wait(self.poll_s)

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def summary(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.poll_s + 10)
        return {"reunloads": len(self.events), "events": self.events[-12:]}


class WindowWatch:
    """窗口期监视：host 内存最低点 + 显存占用最高点。

    本机实测两件事都会发生：/unload 只把显存还给卡（物理内存是 Strata 进程自己占的，实测 50+ GB），
    以及窗口期间 Strata 自己把模型搬回卡上（实测窗口跑到一半 nvidia-smi used 从 ~14 GB 跳到 ~18 GB，
    基准腿卡在显存挤压里 3 分钟不前进）。腿跑在脏窗口里 = 这条腿作废，所以要留下证据。"""

    def __init__(self, interval=3.0, dirty_above_mib=None):
        self.interval = interval
        self.dirty_above_mib = dirty_above_mib
        self._stop = threading.Event()
        self._thread = None
        self.ram_samples = []
        self.gpu_samples = []

    def _loop(self):
        while not self._stop.is_set():
            st = ram_status_gb()
            if st:
                self.ram_samples.append(st)
            used = nvidia_smi_used_mib()
            if used is not None:
                self.gpu_samples.append(used)
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def summary(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval + 3)
        out = {"samples": len(self.ram_samples), "gpu_samples": len(self.gpu_samples)}
        if self.ram_samples:
            avails = [s["avail_phys_gb"] for s in self.ram_samples]
            out.update({"avail_phys_gb_min": min(avails),
                        "avail_phys_gb_avg": round(sum(avails) / len(avails), 2),
                        "avail_phys_gb_last": avails[-1]})
        if self.gpu_samples:
            out.update({"gpu_used_mib_max": max(self.gpu_samples),
                        "gpu_used_mib_avg": round(sum(self.gpu_samples) / len(self.gpu_samples), 1),
                        "gpu_used_mib_last": self.gpu_samples[-1]})
        out["dirty_above_mib"] = self.dirty_above_mib
        out["window_dirty"] = bool(self.dirty_above_mib is not None
                                   and self.gpu_samples
                                   and max(self.gpu_samples) > self.dirty_above_mib)
        return out


def main():
    # Windows 管道默认 gbk、UTF-8 终端/Kilo 按 UTF-8 解码 → 中文日志（[window] 进度/按住/沉降）乱码；
    # 重配 std 流为 UTF-8（控制台宽字符路径不受影响）。env PYTHONIOENCODING=utf-8 是全局兜底，此为入口级双保险。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    opts, task = parse_args(sys.argv[1:])
    bases = {"strata": opts["strata"], "lmstudio": opts["lmstudio"], "ollama": opts["ollama"]}
    try:
        adapter = resolve_provider(opts["provider"], bases=bases, api_key=opts["api_key"])
    except ProviderError as e:
        die(f"{e.code}: {e}")
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "mode_asked": opts["mode"],
           "perf": opts["perf"], "provider": opts["provider"], "strata": opts["strata"],
           "lmstudio": opts["lmstudio"], "ollama": opts["ollama"], "key_source": "n/a",
           "reserve_mib": opts["reserve_mib"], "min_free_mib": opts["min_free_mib"],
           "keep_down": opts["keep_down"], "dry_run": opts["dry_run"], "report": opts["report"]}
    mode = opts["mode"]

    if adapter is None:
        # --provider=none：没有 LLM 要协调。窗口门禁/监视照跑；不卸、不恢复。
        rep["provider_resolved"] = "none"
        if mode != "off":
            rep["mode_note"] = f"provider=none forces mode=off (asked={mode})"
            print(f"[window] provider=none: no LLM to coordinate, mode forced to off (asked={mode})", flush=True)
            mode = "off"
        rep["mode_used"] = mode
        if opts["dry_run"]:
            print(f"[window] DRY RUN -> {json.dumps(rep, ensure_ascii=False)}", flush=True)
            return 0
    else:
        rep["provider_resolved"] = adapter.name
        rep["provider_base"] = adapter.base
        p = adapter.probe()
        if p.get("auth_failed"):
            die(f"Strata auth failed (key source {adapter.key_source}): pass --api-key= or set env STRATA_API_KEY")
        if p["code"] != 200:
            die(f"GET /metrics -> {p['code']} {p['error'] or p['state']}")
        st = p["state"] or {}
        rep["state_before"] = st
        if adapter.name == "strata":
            rep["key_source"] = adapter.key_source
            rep["strata_state_before"] = st.get("state")
            rep["strata_vram_free_mib_before"] = st.get("vram_free_mib")
            rep["strata_expert_cache_mib_before"] = st.get("expert_cache_mib")
            rep["strata_vram_elastic"] = st.get("vram_elastic")
        # 能力探测（承重设计）：逐 provider 探测、绝不假设。Strata 弹性是 opt-in 启动参数：
        # 引擎未带 --vram-elastic 启动 -> /v1/vram 400 -> reserve "unsupported" -> elastic 显式
        # 回落卸载（落码）。带弹性启动的同一引擎回 200 -> 探测自动标 supported，零改码
        # （实测 2026-12-16；tests/test_llm_providers.py 钉住该性质）。
        rep["capabilities"] = adapter.capabilities()
        print(f"[window] provider={adapter.name} capabilities={json.dumps(rep['capabilities'], ensure_ascii=False)}", flush=True)
        # auto 默认 = 全卸载（LLM 卸载，干净卡）。弹性是否可用以 POST /v1/vram 的真实返回为准
        # （unsupported/insufficient -> 显式回落 unload，见开窗段；不静默不硬失败）。
        if mode == "auto":
            mode = "unload"
        rep["mode_used"] = mode
        print(f"[window] mode={mode} (asked={opts['mode']}) provider={adapter.name} "
              f"state={st.get('state', st.get('loaded'))} "
              f"strata_free={st.get('vram_free_mib')}MiB expert_cache={st.get('expert_cache_mib')}MiB "
              f"key={rep['key_source']}", flush=True)

        if opts["dry_run"]:
            print(f"[window] DRY RUN -> {json.dumps(rep, ensure_ascii=False)}", flush=True)
            return 0

    free0 = free_vram_mib()
    rep["free_mib_before"] = free0
    rep["nvidia_smi_free_mib_before"] = nvidia_smi_free_mib()
    rc, opened = 0, False
    try:
        if mode == "elastic" and adapter is not None:
            res = adapter.reserve(int(opts["reserve_mib"]))
            rep["reserve_call"] = {"status": res["code"], "body": res["body"], "result": res["status"]}
            if res["ok"]:
                rep["want_cache_mib"] = res["body"].get("expert_cache_full_mib")
                rep["vram_free_after_reserve"] = res["body"].get("vram_free_mib")
                print(f"[window] reserve -> {res['body'].get('vram_free_mib')}MiB free, expert cache "
                      f"{res['body'].get('expert_cache_mib')}/{res['body'].get('expert_cache_full_mib')}MiB", flush=True)
            elif res["status"] == "unsupported":
                # 显式回落（不 die、不静默）：引擎的 VRAM 命令拒绝（实测 400 = 未带
                # --vram-elastic 启动；opt-in 启动参数，不是能力极限）。
                rep["reserve_fell_back"] = CODE_RESERVE_UNSUPPORTED_FELL_BACK
                mode = "unload"
                rep["mode_used"] = mode
                print(f"[window] {CODE_RESERVE_UNSUPPORTED_FELL_BACK}: engine's VRAM command refused "
                      f"({res['code']} {res['body'].get('error', res['body'])}); falling back to full unload", flush=True)
            elif res["status"] == "insufficient":
                # 显式回落：引擎地板给出的空闲低于所请求的 reserve。
                rep["reserve_fell_back"] = CODE_RESERVE_INSUFFICIENT_FELL_BACK
                mode = "unload"
                rep["mode_used"] = mode
                print(f"[window] {CODE_RESERVE_INSUFFICIENT_FELL_BACK}: engine floor left "
                      f"{res['body'].get('vram_free_mib')}MiB < {int(opts['reserve_mib'])}MiB; "
                      f"falling back to full unload", flush=True)
            else:
                die(f"reserve -> {res['status']} {res['code']} {res['body'].get('error', res['body'])}")
        if mode == "unload" and adapter is not None:
            deadline = time.time() + opts["window_timeout_s"]
            while True:
                res = adapter.unload(wait_s=30, timeout=120)
                rep["unload_call"] = {"status": res["code"], "body": res["body"]}
                if res["ok"]:
                    break
                if res["code"] == 409 or res["status"] == "busy":
                    if time.time() > deadline:
                        die(f"{adapter.name} persistently busy (409 busy), cannot open window: {res['body']}")
                    print("[window] /unload busy, retry after next poll", flush=True)
                    time.sleep(opts["poll_s"])
                    continue
                die(f"POST /unload -> {res['code']} {res['body'].get('error', res['body'])}")

        # 开窗判据：torch 的空闲显存必须到 min_free_mib（显存给回要时间，轮询到超时）
        deadline = time.time() + opts["window_timeout_s"]
        free = free_vram_mib()
        while free is not None and free < opts["min_free_mib"] and time.time() < deadline:
            time.sleep(opts["poll_s"])
            free = free_vram_mib()
        rep["free_mib_window"] = free
        rep["nvidia_smi_free_mib_window"] = nvidia_smi_free_mib()
        opened = True
        print(f"[window] window open: torch_free={free}MiB nvidia_smi={nvidia_smi_free_mib()}MiB "
              f"(min={opts['min_free_mib']}MiB)", flush=True)
        if free is not None and free < opts["min_free_mib"] and not opts["allow_dirty"]:
            die(f"window not clean: free={free}MiB < {opts['min_free_mib']}MiB (add --allow-dirty to force)")

        # host 内存档：/unload 只把显存还给卡，物理内存是 Strata 进程自己占的（实测 50+ GB）。
        # --settle-ram-gb=N：等它把内存还出来（轮询到超时）；--min-free-ram-gb=N：等不到就不开跑。
        rep["ram_at_window"] = ram_status_gb()
        rep["top_ws_at_window"] = top_ws_procs()
        if rep["ram_at_window"]:
            print(f"[window] RAM at open: avail={rep['ram_at_window']['avail_phys_gb']}GB "
                  f"committed={rep['ram_at_window']['committed_gb']}GB "
                  f"load={rep['ram_at_window']['load_percent']}% "
                  f"top_procs={rep['top_ws_at_window'][:3]}", flush=True)
        if opts["settle_ram_gb"] > 0:
            deadline = time.time() + opts["window_timeout_s"]
            ram = ram_status_gb()
            while ram and ram["avail_phys_gb"] < opts["settle_ram_gb"] and time.time() < deadline:
                time.sleep(opts["poll_s"])
                ram = ram_status_gb()
            rep["ram_after_settle"] = ram
            rep["top_ws_after_settle"] = top_ws_procs()
            print(f"[window] RAM after settle: avail={(ram or {}).get('avail_phys_gb')}GB "
                  f"(target {opts['settle_ram_gb']}GB) top_procs={rep['top_ws_after_settle'][:3]}", flush=True)
        # 门禁判据的 ram 字典：沉降过用 ram_after_settle，没沉降（--settle-ram-gb=0）用 ram_at_window。
        # 既往 bug：条件用 .get(..., ram_at_window) 兜底、体内却直取 rep["ram_after_settle"]，
        # 只给 --min-free-ram-gb 不给 --settle-ram-gb 时 KeyError。统一取一次、条件与消息同源。
        _ram_gate = rep.get("ram_after_settle") or rep.get("ram_at_window")
        if (opts["min_free_ram_gb"] > 0 and _ram_gate
                and _ram_gate["avail_phys_gb"] < opts["min_free_ram_gb"]
                and not opts["allow_dirty"]):
            die(f"host RAM not clean: avail {_ram_gate['avail_phys_gb']}GB < "
                f"{opts['min_free_ram_gb']}GB (Strata has not returned RAM; add --allow-dirty to force)")

        if opts["engine_session_unload"]:
            code, out, _ = engine_session_unload(opts["engine"])
            rep["engine_session_unload"] = {"status": code, "body": out}
            print(f"[window] engine session unload -> {code} {out}", flush=True)

        # 窗口期只跑本地脚本：主任务 + 全部 --cmd 都在同一个窗口里按序跑完，恢复只做一次。
        # 绊线：窗口期间谁把模型搬回卡上（nvidia-smi used 越过「开窗判据对应的占用」），这条腿作废。
        smi_total = nvidia_smi_total_mib()
        # 脏线的默认算法（total - min_free + 2000）只抓"别人的模型搬回卡上"：本腿自己就要吃十几 GB，
        # 拿它当"本腿超预算"用必然误报（int8 腿峰值 13969 MiB > 脏线 8455 MiB）。要卡本腿预算就显式给
        # `--dirty-above-mib`（= 本腿允许的 used 上限，含自家模型）。
        dirty_above = (int(opts["dirty_above_mib"]) if opts["dirty_above_mib"] > 0
                       else (None if smi_total is None
                             else smi_total - int(opts["min_free_mib"]) + 2000))
        rep["dirty_above_mib"] = dirty_above
        watch = WindowWatch(dirty_above_mib=dirty_above)
        watch.start()
        hold = None
        if opts["hold_down"]:
            if adapter is None:
                rep["hold_down"] = {"skipped": "provider=none: no LLM to hold down"}
                print("[window] hold-down skipped (provider=none)", flush=True)
            else:
                hold = HoldDown(adapter, int(opts["min_free_mib"]), opts["poll_s"])
                hold.start()
                print(f"[window] hold-down mode on: re-unload whenever {adapter.name} tries to return to the card during the window", flush=True)
        cmds = [task] + [c for c in opts["cmds"] if c.strip()]
        rcs = []
        t0 = time.perf_counter()
        for i, cmd in enumerate(cmds):
            shown = cmd if isinstance(cmd, str) else " ".join(cmd)
            print(f"[window] RUN [{i + 1}/{len(cmds)}] {shown}", flush=True)
            t1 = time.perf_counter()
            try:
                rcs.append(subprocess.run(cmd, cwd=str(ROOT), shell=isinstance(cmd, str)).returncode)  # noqa: PLW1510
                err = None
            except OSError as e:
                rcs.append(1)
                err = f"{type(e).__name__}: {e}"
                print(f"[window] task failed to spawn: {e} (task list must start with 'python')", flush=True)
            rep.setdefault("tasks", []).append({"cmd": shown, "rc": rcs[-1], "error": err,
                                                "seconds": round(time.perf_counter() - t1, 2)})
        rep["task_rc"] = max(rcs)
        rep["task_error"] = None
        rep["task_seconds"] = round(time.perf_counter() - t0, 2)
        if hold:
            rep["hold_down"] = hold.summary()
            print(f"[window] hold-down: re-unloaded {rep['hold_down']['reunloads']} times during the window", flush=True)
        rep["window_watch"] = watch.summary()
        ww = rep["window_watch"]
        if ww.get("samples"):
            print(f"[window] window watch {ww['samples']} samples: host avail min={ww.get('avail_phys_gb_min')}GB "
                  f"avg={ww.get('avail_phys_gb_avg')}GB | nvidia-smi used max={ww.get('gpu_used_mib_max')}MiB"
                  f" (dirty line {dirty_above}MiB)", flush=True)
        if ww.get("window_dirty"):
            print(f"[window] window polluted: VRAM use spiked to {ww.get('gpu_used_mib_max')}MiB > "
                  f"{dirty_above}MiB during the window — a model returned to the card (Strata reload / other process), numbers invalid", flush=True)
        rep["window_dirty"] = bool(ww.get("window_dirty"))
        rc = rep["task_rc"]

    finally:
        rep["free_mib_after_task"] = free_vram_mib()
        # 恢复前后的 host 内存对比：证明「restore 把 LLM 的 host 内存拉回多少」（实测 ~55 GB）。
        rep["ram_after_task"] = ram_status_gb()
        rep["top_ws_after_task"] = top_ws_procs()
        if adapter is None or opts["keep_down"] or not opened:
            rep["restore"] = "skipped"
            reason = (f"provider=none, keep_down={opts['keep_down']}, opened={opened}" if adapter is None
                      else f"keep_down={opts['keep_down']}, opened={opened}")
            print(f"[window] restore skipped ({reason})", flush=True)
        else:
            t1 = time.perf_counter()
            # mode=off 没有卸载动作要恢复：ok 必须从 True 起（旧代码从 False 起，收尾会误报「恢复失败」并 rc=3），
            # 且 rep["restore"] 必须落一个值（旧代码不落，收尾打印 rep["restore"] 直接 KeyError、report 写不出去）。
            ok = True
            if mode == "elastic":
                res = adapter.reserve_release()
                body = res["body"]
                cache = body.get("expert_cache_mib")
                # want = 恢复后应有的 expert cache 基线。只在 reserve 真的应用过（result=ok）时
                # 才拿窗口前基线兜底；deferred（开窗时模型未载，预留顺延）没有缓存要填回 -> 不设门禁。
                reserve_result = (rep.get("reserve_call") or {}).get("result")
                if reserve_result == "ok":
                    want = rep.get("want_cache_mib") or rep.get("strata_expert_cache_mib_before") or 0
                else:
                    want = rep.get("want_cache_mib") or 0
                if want:
                    filled = (cache or 0) >= 0.6 * want
                    cache_gate = "ok" if filled else "below-60%"
                else:
                    filled, cache_gate = None, "unavailable"
                # "not loaded" 也算恢复成功：预留已交还（装载时生效），模型会在下次会话自动载回
                # （新语义下 elastic 可能在模型未载时开窗 = deferred；旧代码只认 "ok"，见 plan P1.4）。
                ok = res["status"] in ("ok", "not loaded") and (not want or bool(filled))
                rep["restore"] = {"mode": "elastic", "status": res["code"], "body": body,
                                  "expert_cache_mib_after": cache,
                                  "vram_free_mib_after": body.get("vram_free_mib"),
                                  "cache_refilled": bool(filled), "cache_gate": cache_gate}
            elif mode == "unload":
                if adapter.load_proactive:
                    res = adapter.load()
                    ok = res["ok"]
                    rep["restore"] = {"mode": "unload",
                                      "load": {"status": res["code"], "ok": res["ok"],
                                               "body": res["body"], "note": res.get("note", "")}}
                else:
                    rep["restore"] = {"mode": "unload",
                                      "skipped": f"no proactive load: {adapter.auto_load_note}"}
            else:
                rep["restore"] = {"mode": mode, "skipped": "no restore step for this mode"}
            rep["restore_seconds"] = round(time.perf_counter() - t1, 2)
            rep["free_mib_after_restore"] = free_vram_mib()
            rep["ram_after_restore"] = ram_status_gb()
            rep["top_ws_after_restore"] = top_ws_procs()
            restore_info = rep["restore"] if isinstance(rep.get("restore"), dict) else {}
            cache_after = restore_info.get("expert_cache_mib_after")
            cache_gate = restore_info.get("cache_gate", "skipped")
            print(f"[window] restore ({mode}) ok={ok} in {rep['restore_seconds']}s "
                  f"free={rep['free_mib_after_restore']}MiB cache={cache_after}MiB gate={cache_gate}", flush=True)
            if not ok:
                print(f"[window] restore failed: LLM may still be unloaded, go to {MONITOR_PAGE} and click Load", flush=True)
                rc = rc or 3

    Path(rep["report"]).write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")
    print(f"[window] {'PASS' if rc == 0 else 'FAIL'} rc={rc} mode={mode} -> {rep['report']}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())



