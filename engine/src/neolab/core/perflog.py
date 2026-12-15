"""阶段计时日志（性能定位）：一发作业一行一条 `[neolab]` 前缀的 stderr 行，逐段秒数与峰值显存。

为什么要它：`spans` / `stage_seconds` 只躺在响应 JSON 与 `timings.jsonl` 里 —— 定位"这一发慢在哪一段"
要先跑完再开账本。这一份把同一本账**实时**打到 stderr：阶段一收尾就落一行，卡在哪一段当场看得见。
行协议（与 CLI `--progress` 同一条通道、同一前缀，stdout 恒为一份 JSON 的口径不变）：

    [neolab] job=<id> stage=<名> <k>=<v> ... t=<相对起点的秒>s
    [neolab] job=<id> stage=<名> resources alloc_mib=... reserved_mib=... free_mib=... peak_mib=...
    [neolab] job=<id> strategy=<决策名> <k>=<v> ... t=<相对起点的秒>s

  · `stage=` 是阶段机 / 媒体核心在边界上打的分段名（`load.dit_load` / `condition` / `sampling` /
    `decode` / `post.write_mp4` / `job.done` ...）；
  · 通用键：`seconds`（本段墙钟）/ `peak_mib`（打点时显存峰值）/ `queue`（排队秒，作业行带）；
  · 家族经 `timing.span(options, "<名>")` 打的内部段（`family.load.te` / `family.decode.tae` ...）
    同一条通道落行 —— 阶段机的 `Timing` 就是唯一账本，日志行只是它的镜像；
  · `resources` 行：阶段边界上的资源占用（显存 allocated/reserved/free/峰值；有宿主驻留账时
    另带 `cpu_resident_mib` / `host_shadow_mib`）—— 全零账（无卡会话）不落行；
  · `strategy=` 行：关键策略决策当场落一行（流式档 / 驻留落地 / 预算预估 / 会话复用 / 升回 /
    碎片守卫 / 清池 / 条件缓存），判据的数随行走 —— "为什么走这条路"不必事后翻账本。

四条口径：
1. **只读账，不改数值路径**：阶段边界与家族分段点打点，前向 / 量化 / 装载本身一行不改；
2. **stderr 单写者**：行带 `[neolab]` 前缀、整行一次 write+flush（与 CLI `_poll_loop` 同纪律），
   多线程（服务进程的作业线程 / aiohttp 事件循环）不交错；stdout 永不落日志；
3. **关着就是零开销**：`NEO_PERF_LOG=0` 时 `PerfLog` 是空操作（不发一行、不读时钟之外的东西），
   默认开 —— 定位性能问题不该先改环境变量；
4. **写失败不砸作业**：账是账不是产物（与 `timing_log.py` 同一条纪律），流写不进去落一条
   warning 后静默。
"""
import logging
import os
import sys
import time

logger = logging.getLogger(__name__)

PREFIX = "[neolab]"

# 显存峰值换算（打点时读一次 torch 峰值账；非 CUDA 设备 = 0，不抛）
_MIB = 1024 * 1024


def enabled():
    """开关：`NEO_PERF_LOG` 显式 0/false/off/no = 关，其余（含未设）= 开。"""
    val = os.environ.get("NEO_PERF_LOG", "1").strip().lower()
    return val not in ("0", "false", "off", "no")


def _peak_mib(device):
    """当前显存峰值（MiB，1 位小数）；非 CUDA / 读不到 = 0.0，绝不抛。"""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        return round(int(torch.cuda.max_memory_allocated(device)) / _MIB, 1)
    except Exception:
        return 0.0


class PerfLog:
    """一发作业的 stderr 计时账：阶段一行一条，收尾 `job.done` 汇总一行。

    `device` 只用来读显存峰值（可 None = 不读）；`t0` 默认构造时刻，作业侧显式传
    （会话起点 / 入队时刻，`queue=` 与 `t=` 才同轴）。
    """

    def __init__(self, job_id="", device=None, t0=None, stream=None):
        self.job_id = str(job_id or "")
        self.device = device
        self.t0 = t0 if t0 is not None else time.perf_counter()
        self.stream = stream
        self.on = enabled()

    def _emit(self, head, **fields):
        """一行 = 头串 + 键值对 + 相对秒。头串由调用方给全（`stage=<名>` /
        `stage=<名> resources` / `strategy=<决策名>`），这里只管拼与写。"""
        if not self.on:
            return
        parts = [f"job={self.job_id}" if self.job_id else "", head]
        for key, val in fields.items():
            if val is None:
                continue
            parts.append(f"{key}={val}")
        parts.append(f"t={round(time.perf_counter() - self.t0, 3)}s")
        line = PREFIX + " " + " ".join(p for p in parts if p) + "\n"
        try:
            (self.stream or sys.stderr).write(line)
            (self.stream or sys.stderr).flush()
        except Exception as exc:
            logger.warning("perf-log stream write failed: %s", exc)
            self.on = False        # 流坏了就不再试（一次失败后静默，不刷屏）

    def stage(self, name, seconds, **extra):
        """一段收尾：`stage=<名> seconds=<s> peak_mib=<峰> t=<相对秒>`。"""
        fields = {"seconds": round(float(seconds), 3), "peak_mib": _peak_mib(self.device)}
        fields.update(extra)
        self._emit(f"stage={name}", **fields)

    def mark(self, name, **fields):
        """无墙钟的标记行（作业起点这类事件；不带 seconds，也不默认带峰值）。"""
        self._emit(f"stage={name}", **fields)

    def done(self, seconds, **fields):
        """收尾汇总行：`stage=job.done seconds=<整发> ...`。"""
        fields.setdefault("peak_mib", _peak_mib(self.device))
        self._emit("stage=job.done", seconds=round(float(seconds), 3), **fields)

    def fail(self, code, message):
        """失败行：错误码 + 一句话（作业失败当场看得见卡在哪一段之后）。"""
        self._emit("stage=job.failed", code=code, note=str(message)[:200])

    def strategy(self, name, **fields):
        """策略行：关键决策当场落一行（`strategy=<决策名> ...`，不带 seconds）。

        判据的数随行走（ est、margin、usable、want/mode ...）；值为 None 的键跳过
        （判据缺席 ≠ 判据为 0，见 `_emit`）。
        """
        self._emit(f"strategy={name}", **fields)

    def resources(self, stage, rec, info=None):
        """资源占用行：阶段边界上的显存/主存账（`rec` 是快照记录，字节进、MiB 出）。

        全零账（无卡会话且无宿主驻留）不落行 —— 零值刷屏不是信息。
        """
        if not self.on:
            return
        info = info or {}
        alloc = round(int(rec.get("allocated", 0)) / _MIB, 1)
        reserved = round(int(rec.get("reserved", 0)) / _MIB, 1)
        free = round(int(rec.get("free", 0)) / _MIB, 1)
        cpu = round(int(info.get("cpu_resident_bytes", 0)) / _MIB, 1)
        shadow = round(sum(int(v) for v in (info.get("host_shadow_bytes") or {}).values()) / _MIB, 1)
        if not (alloc or reserved or free or cpu or shadow):
            return
        fields = {"alloc_mib": alloc, "reserved_mib": reserved, "free_mib": free,
                  "peak_mib": _peak_mib(self.device)}
        if cpu:
            fields["cpu_resident_mib"] = cpu
        if shadow:
            fields["host_shadow_mib"] = shadow
        self._emit(f"stage={stage} resources", **fields)
