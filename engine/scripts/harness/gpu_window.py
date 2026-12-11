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
          压到 1 GiB 级、窗口期 LLM 常驻留卡上，本引擎实测对 POST /v1/vram 返回 400（this engine cannot
          resize its VRAM use），不认弹性。弹性失败（POST /v1/vram 非 200）时直接报错，不静默降级成卸载。
  elastic 显式要弹性：POST /v1/vram {"reserve_mib": N}，秒级归还/收回。
          （新 schema 的 /metrics 不再带 vram_elastic 字段；以 POST /v1/vram 的真实返回为准。）
  unload  全卸载：POST /unload -> 任务 -> POST /load（干净卡；恢复要等引擎起来，实测 engine_ready_s=946）。
  off     不动 Strata（卡本来就空时用）。
  --perf  性能测量档：强制 unload（与 --mode=unload 同路）。弹性会把 expert cache 压成小段、残留分配污染显存账与步时，
          性能数字必须在干净卡上测；--perf 与 --mode=elastic 同时给 = 直接报错。

控制口契约（读 serve/server.py 实测，别再摸）：
  GET  /metrics         -> {engine:{...}, live:{state, queued}, hardware:{gpu_mem_used, gpu_mem_total}}
                         （新 schema 不再带 vram_free_mib / expert_cache_mib / vram_elastic；
                           恢复验证一律走 /v1/vram 响应 body，不再依赖 /metrics 的字段）
  POST /v1/vram         {"reserve_mib": N|null, "device": null} -> {"status":"ok", vram_free_mib, expert_cache_mib, expert_slots}
                          null = 回到启动时的预留（恢复就用这个，不回填测量值）
  POST /unload[?wait=s] -> 200 {"status":"unloaded"|"not loaded"|"unsupported"} / 409 {"status":"busy"}
  POST /load            -> 200 {"status":"loaded"} / 503 {"error":...} + Retry-After（显存不够 / 引擎在起）
  三条控制口都要 Authorization: Bearer <key> + Content-Type: application/json + 带 body，
  且请求不能带 Origin 头（_own_page：无 Origin 视作非浏览器 -> 放行）。urllib 默认不发 Origin。
  key 取 --api-key= > env STRATA_API_KEY > 扫 %LOCALAPPDATA%\\Strata\\launch\\*.json 里 port 匹配的 api_key。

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
    性能数字只在 --perf 窗口里取。本引擎实测对 POST /v1/vram 返回 400（引擎不认弹性：this engine cannot
    resize its VRAM use），所以 auto 默认全卸载，弹性只显式要；弹性恢复仍按响应 body 验证。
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
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports" / "gpu_window.json"
MONITOR_PAGE = "http://127.0.0.1:8080/#monitor"
DEFAULT_STRATA = "http://127.0.0.1:8080"
DEFAULT_ENGINE = "http://127.0.0.1:8765"
LAUNCH_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "Strata" / "launch"
MODES = ("auto", "elastic", "unload", "off")
FLAGS = ("keep-down", "perf", "allow-dirty", "engine-session-unload", "dry-run", "hold-down")
INTS = ("reserve-mib", "min-free-mib", "window-timeout-s", "restore-timeout-s", "poll-s",
        "settle-ram-gb", "min-free-ram-gb", "dirty-above-mib")
STRINGS = ("mode", "strata", "engine", "api-key", "report")
LISTS = ("cmd",)


def die(msg):
    print(f"[window] FAIL {msg}", flush=True)
    sys.exit(2)


def parse_args(argv):
    opts = {"mode": "auto", "strata": DEFAULT_STRATA, "engine": DEFAULT_ENGINE, "api_key": "",
            "reserve_mib": 20000, "min_free_mib": 18000, "poll_s": 2.0, "window_timeout_s": 180.0,
            "restore_timeout_s": 1500.0, "keep_down": False, "perf": False, "allow_dirty": False,
            "engine_session_unload": False, "dry_run": False, "report": str(REPORT),
            "settle_ram_gb": 0.0, "min_free_ram_gb": 0.0, "hold_down": False,
            "dirty_above_mib": 0.0, "cmds": []}
    # `--` 之后整段是任务命令，窗口参数只吃 `--` 之前的 --key=value
    split = argv.index("--") if "--" in argv else len(argv)
    left, task = argv[:split], argv[split + 1:]
    for a in left:
        if not a.startswith("--"):
            die(f"窗口参数要 --key=value（`--` 之后才是任务命令）：{a}")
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
            die(f"未知窗口参数：--{k}")
    if opts["mode"] not in MODES:
        die(f"--mode 只认 {MODES}")
    if opts["perf"] and opts["mode"] == "elastic":
        die("--perf 不能配 --mode=elastic：弹性会污染性能测量（要弹性就别打 --perf）")
    if opts["perf"]:
        opts["mode"] = "unload"
    if not task and not opts["dry_run"]:
        die("`--` 之后要给任务命令（--dry-run 可以不给）")
    return opts, task


def http_json(base, path, key, body=None, timeout=30):
    """本地控制口的 JSON 读写：body=None 走 GET，dict 走 POST。故意不发 Origin 头（见模块 docstring）。"""
    req = urllib.request.Request(base + path, method="POST" if body is not None else "GET")
    if body is not None:
        req.data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.status, (json.loads(raw) if raw.strip() else {}), {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"raw": raw[:300]}
        return e.code, parsed, {k.lower(): v for k, v in e.headers.items()}
    except OSError as e:
        return 0, {"error": {"message": f"{type(e).__name__}: {e}"}}, {}


def find_api_key(cli_key, base):
    """key 优先级：命令行 > env STRATA_API_KEY > Strata\\launch\\*.json 里 port 匹配的 api_key。"""
    if cli_key:
        return cli_key, "cli"
    env = os.environ.get("STRATA_API_KEY")
    if env:
        return env, "env"
    if not LAUNCH_DIR.is_dir():
        return "", "none"
    port = base.rsplit(":", 1)[-1].split("/")[0]
    hits = []
    for p in sorted(LAUNCH_DIR.glob("*.json")):
        try:
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(cfg, dict) or str(cfg.get("port", "")) != port:
            continue
        v = cfg.get("api_key")
        if isinstance(v, str) and v.startswith("sk-"):
            hits.append(v)
    return (hits[0], "launch-json") if hits else ("", "none")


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
    窗口期间只要它回来，腿就跑在脏环境里 —— 这里轮询 /metrics，看到它开始加载/显存被吃回就再卸一次。"""

    BUSY_STATES = ("reading", "generating", "queued", "loading", "starting")

    def __init__(self, base, key, min_free_mib, poll_s=2.0):
        self.base, self.key = base, key
        self.min_free_mib = min_free_mib
        self.poll_s = poll_s
        self._stop = threading.Event()
        self._thread = None
        self.events = []

    def _loop(self):
        while not self._stop.is_set():
            _code, st, _ = http_json(self.base, "/metrics", self.key, timeout=15)
            eng = st.get("engine") or {}
            live = st.get("live") or {}
            free = eng.get("vram_free_mib")
            state = live.get("state")
            needs = (free is not None and free < self.min_free_mib) or state in self.BUSY_STATES
            if needs:
                t0 = time.perf_counter()
                code2, out2, _ = http_json(self.base, "/unload?wait=5", self.key, {}, timeout=90)
                self.events.append({"t": time.strftime("%H:%M:%S"), "state": state,
                                    "vram_free_mib": free, "unload_status": code2,
                                    "unload_body": out2.get("status") or out2.get("error"),
                                    "seconds": round(time.perf_counter() - t0, 2)})
                print(f"[window] 按住：state={state} vram_free={free}MiB -> 再卸 "
                      f"{code2} {out2.get('status') or out2.get('error')}", flush=True)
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
    opts, task = parse_args(sys.argv[1:])
    key, key_src = find_api_key(opts["api_key"], opts["strata"])
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "mode_asked": opts["mode"],
           "perf": opts["perf"], "strata": opts["strata"], "key_source": key_src,
           "reserve_mib": opts["reserve_mib"], "min_free_mib": opts["min_free_mib"],
           "keep_down": opts["keep_down"], "dry_run": opts["dry_run"], "report": opts["report"]}

    code, st, _ = http_json(opts["strata"], "/metrics", key)
    if code == 401:
        die(f"Strata 鉴权失败（key 来源 {key_src}）：给 --api-key= 或设 env STRATA_API_KEY")
    if code != 200:
        die(f"GET /metrics -> {code} {st.get('error', st)}")
    eng, live = st.get("engine", {}), st.get("live", {})
    rep["strata_state_before"] = live.get("state")
    rep["strata_vram_free_mib_before"] = eng.get("vram_free_mib")
    rep["strata_expert_cache_mib_before"] = eng.get("expert_cache_mib")
    rep["strata_vram_elastic"] = eng.get("vram_elastic")
    # auto 默认 = 全卸载（LLM 卸载，干净卡）。新 schema 的 /metrics 不再带 vram_elastic，弹性是否可用以
    # POST /v1/vram 的真实返回为准（失败即 die，见开窗段）。
    mode = opts["mode"]
    if mode == "auto":
        mode = "unload"
    rep["mode_used"] = mode
    print(f"[window] mode={mode} (asked={opts['mode']}) state={live.get('state')} "
          f"strata_free={eng.get('vram_free_mib')}MiB expert_cache={eng.get('expert_cache_mib')}MiB "
          f"key={key_src}", flush=True)

    if opts["dry_run"]:
        print(f"[window] DRY RUN -> {json.dumps(rep, ensure_ascii=False)}", flush=True)
        return 0

    free0 = free_vram_mib()
    rep["free_mib_before"] = free0
    rep["nvidia_smi_free_mib_before"] = nvidia_smi_free_mib()
    rc, opened = 0, False
    try:
        if mode == "elastic":
            code, out, _ = http_json(opts["strata"], "/v1/vram", key,
                                     {"reserve_mib": int(opts["reserve_mib"]), "device": None}, timeout=330)
            rep["reserve_call"] = {"status": code, "body": out}
            if code != 200:
                die(f"POST /v1/vram -> {code} {out.get('error', out)}（引擎不认弹性：要全卸载就显式 --mode=unload）")
            rep["want_cache_mib"] = out.get("expert_cache_full_mib")
            rep["vram_free_after_reserve"] = out.get("vram_free_mib")
            print(f"[window] reserve -> {out.get('vram_free_mib')}MiB free, expert cache "
                  f"{out.get('expert_cache_mib')}/{out.get('expert_cache_full_mib')}MiB", flush=True)
        elif mode == "unload":
            deadline = time.time() + opts["window_timeout_s"]
            while True:
                code, out, _ = http_json(opts["strata"], "/unload?wait=30", key, {}, timeout=120)
                rep["unload_call"] = {"status": code, "body": out}
                if code == 200 and out.get("status") in ("unloaded", "not loaded", "unsupported"):
                    break
                if code == 409 or out.get("status") == "busy":
                    if time.time() > deadline:
                        die(f"Strata 一直忙（409 busy），窗口开不了：{out}")
                    print("[window] /unload busy，等一轮再试", flush=True)
                    time.sleep(opts["poll_s"])
                    continue
                die(f"POST /unload -> {code} {out.get('error', out)}")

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
            die(f"窗口不干净：free={free}MiB < {opts['min_free_mib']}MiB（要硬跑加 --allow-dirty）")

        # host 内存档：/unload 只把显存还给卡，物理内存是 Strata 进程自己占的（实测 50+ GB）。
        # --settle-ram-gb=N：等它把内存还出来（轮询到超时）；--min-free-ram-gb=N：等不到就不开跑。
        rep["ram_at_window"] = ram_status_gb()
        rep["top_ws_at_window"] = top_ws_procs()
        if rep["ram_at_window"]:
            print(f"[window] RAM 开窗时 可用={rep['ram_at_window']['avail_phys_gb']}GB "
                  f"已提交={rep['ram_at_window']['committed_gb']}GB "
                  f"占用率={rep['ram_at_window']['load_percent']}% "
                  f"最大进程={rep['top_ws_at_window'][:3]}", flush=True)
        if opts["settle_ram_gb"] > 0:
            deadline = time.time() + opts["window_timeout_s"]
            ram = ram_status_gb()
            while ram and ram["avail_phys_gb"] < opts["settle_ram_gb"] and time.time() < deadline:
                time.sleep(opts["poll_s"])
                ram = ram_status_gb()
            rep["ram_after_settle"] = ram
            rep["top_ws_after_settle"] = top_ws_procs()
            print(f"[window] RAM 沉降后 可用={(ram or {}).get('avail_phys_gb')}GB "
                  f"(目标 {opts['settle_ram_gb']}GB) 最大进程={rep['top_ws_after_settle'][:3]}", flush=True)
        # 门禁判据的 ram 字典：沉降过用 ram_after_settle，没沉降（--settle-ram-gb=0）用 ram_at_window。
        # 既往 bug：条件用 .get(..., ram_at_window) 兜底、体内却直取 rep["ram_after_settle"]，
        # 只给 --min-free-ram-gb 不给 --settle-ram-gb 时 KeyError。统一取一次、条件与消息同源。
        _ram_gate = rep.get("ram_after_settle") or rep.get("ram_at_window")
        if (opts["min_free_ram_gb"] > 0 and _ram_gate
                and _ram_gate["avail_phys_gb"] < opts["min_free_ram_gb"]
                and not opts["allow_dirty"]):
            die(f"host 内存不干净：可用 {_ram_gate['avail_phys_gb']}GB < "
                f"{opts['min_free_ram_gb']}GB（Strata 没把内存还出来；要硬跑加 --allow-dirty）")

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
            hold = HoldDown(opts["strata"], key, int(opts["min_free_mib"]), opts["poll_s"])
            hold.start()
            print("[window] 按住模式开启：窗口期间 Strata 一尝试回卡就再卸", flush=True)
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
                print(f"[window] task failed to spawn: {e}（任务列表要以 'python' 开头）", flush=True)
            rep.setdefault("tasks", []).append({"cmd": shown, "rc": rcs[-1], "error": err,
                                                "seconds": round(time.perf_counter() - t1, 2)})
        rep["task_rc"] = max(rcs)
        rep["task_error"] = None
        rep["task_seconds"] = round(time.perf_counter() - t0, 2)
        if hold:
            rep["hold_down"] = hold.summary()
            print(f"[window] 按住：窗口期间再卸 {rep['hold_down']['reunloads']} 次", flush=True)
        rep["window_watch"] = watch.summary()
        ww = rep["window_watch"]
        if ww.get("samples"):
            print(f"[window] 窗口期监视 {ww['samples']} 次：host 可用最低={ww.get('avail_phys_gb_min')}GB "
                  f"均值={ww.get('avail_phys_gb_avg')}GB｜nvidia-smi used 最高={ww.get('gpu_used_mib_max')}MiB"
                  f"（脏线 {dirty_above}MiB）", flush=True)
        if ww.get("window_dirty"):
            print(f"[window] 窗口被污染：窗口期间显存占用冲到 {ww.get('gpu_used_mib_max')}MiB > "
                  f"{dirty_above}MiB —— 有模型搬回卡上（Strata 重载/别的进程抢占），本轮数字作废", flush=True)
        rep["window_dirty"] = bool(ww.get("window_dirty"))
        rc = rep["task_rc"]

    finally:
        rep["free_mib_after_task"] = free_vram_mib()
        # 恢复前后的 host 内存对比：证明「restore 把 LLM 的 host 内存拉回多少」（实测 ~55 GB）。
        rep["ram_after_task"] = ram_status_gb()
        rep["top_ws_after_task"] = top_ws_procs()
        if opts["keep_down"] or not opened:
            rep["restore"] = "skipped"
            print(f"[window] restore skipped (keep_down={opts['keep_down']}, opened={opened})", flush=True)
        else:
            t1 = time.perf_counter()
            # mode=off 没有卸载动作要恢复：ok 必须从 True 起（旧代码从 False 起，收尾会误报「恢复失败」并 rc=3），
            # 且 rep["restore"] 必须落一个值（旧代码不落，收尾打印 rep["restore"] 直接 KeyError、report 写不出去）。
            ok = True
            want = rep.get("want_cache_mib") or rep["strata_expert_cache_mib_before"] or 0
            if mode == "elastic":
                code, out, _ = http_json(opts["strata"], "/v1/vram", key, {"reserve_mib": None}, timeout=330)
                cache = out.get("expert_cache_mib")
                if want:
                    filled = (cache or 0) >= 0.6 * want
                    cache_gate = "ok" if filled else "below-60%"
                else:
                    filled, cache_gate = None, "unavailable"
                ok = code == 200 and out.get("status") == "ok" and (not want or bool(filled))
                rep["restore"] = {"mode": "elastic", "status": code, "body": out,
                                 "expert_cache_mib_after": cache,
                                 "vram_free_mib_after": out.get("vram_free_mib"),
                                 "cache_refilled": bool(filled), "cache_gate": cache_gate}
            elif mode == "unload":
                tries = []
                deadline = time.time() + opts["restore_timeout_s"]
                while time.time() < deadline:
                    code, out, hdr = http_json(opts["strata"], "/load", key, {}, timeout=1200)
                    tries.append({"status": code, "body": out.get("status") or out.get("error"),
                                  "retry_after": hdr.get("retry-after")})
                    ok = code == 200 and out.get("status") == "loaded"
                    if ok:
                        break
                    time.sleep(float(hdr.get("retry-after") or opts["poll_s"]))
                # `/load` 200 只代表命令收下，不代表 LLM 真回到卡上：本机实测 /load 0.01s 就回 loaded，
                # 而 expert cache 还在 6548/13068 MiB 慢慢填 —— 下一轮任务会和这段热身抢显存。
                # 恢复必须等 expert cache 填回窗口前的量级才算数。新 schema 的 /metrics 无字段时，
                # cache_gate 明确标注 unavailable：/load 200 仍算恢复成功，但不当缓存在的证据。
                if want:
                    deadline = time.time() + opts["restore_timeout_s"]
                    filled = False
                    while time.time() < deadline:
                        _code2, st2, _ = http_json(opts["strata"], "/metrics", key)
                        eng2 = st2.get("engine") or {}
                        filled = (eng2.get("expert_cache_mib") or 0) >= 0.6 * want
                        if filled:
                            break
                        time.sleep(opts["poll_s"])
                    cache_gate = "ok" if filled else "below-60%"
                else:
                    filled, cache_gate = None, "unavailable"
                _code3, st3, _ = http_json(opts["strata"], "/metrics", key)
                eng3 = st3.get("engine") or {}
                rep["restore"] = {"mode": "unload", "loaded": ok, "tries": tries[-6:],
                                  "state_after": (st3.get("live") or {}).get("state"),
                                  "expert_cache_mib_after": eng3.get("expert_cache_mib"),
                                  "vram_free_mib_after": eng3.get("vram_free_mib"),
                                  "cache_refilled": bool(filled), "cache_gate": cache_gate}
                ok = ok and (filled is None or bool(filled))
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
                print(f"[window] 恢复失败：LLM 可能还卸着，去 {MONITOR_PAGE} 点「加载」", flush=True)
                rc = rc or 3

    Path(rep["report"]).write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")
    print(f"[window] {'PASS' if rc == 0 else 'FAIL'} rc={rc} mode={mode} -> {rep['report']}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())



