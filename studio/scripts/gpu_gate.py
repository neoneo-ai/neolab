"""冒烟脚本的 GPU 闸（M9c）：出图 / 出片判据默认不跑，手动端到端才跑，跑之前先看卡闲不闲。

口径：
- **默认不跑**：自动冒烟（CI、`pytest` 后的例行冒烟）不许占 GPU —— 出图与出片判据一律 SKIP，
  留给手动端到端。要跑就显式 `--gpu`（或环境变量 `NEO_SMOKE_GPU=1`）。
- **请求了也要看卡**：`--gpu` 只是「我要跑」，不是「一定要跑」。`nvidia-smi` 探到忙
  （利用率越线，或空闲显存不够）就 SKIP 生成那几条，不排队、不抢占、不报假失败。
- **探不到就当忙**：`nvidia-smi` 不在、超时、输出认不出 —— 这一律按「不能跑」处理。
  猜一个「应该空闲」然后把自己的活压进别人正在跑的显存里，是最贵的那种猜。

阈值可覆盖（环境变量）：
  NEO_SMOKE_GPU_UTIL_MAX  利用率上限 %（默认 20）
  NEO_SMOKE_GPU_FREE_MIN  空闲显存下限 MiB（默认 8000）
  NEO_SMOKE_GPU           =1/true/yes 等价于 --gpu

本模块纯 stdlib、不 import 应用层：它是开发侧的闸，不是产品功能。
"""
import os
import subprocess

UTIL_MAX = 20        # %：利用率到这个数就算有人在跑活
FREE_MIN = 8000      # MiB：空闲显存低于这个数就别往里塞模型
SMI_TIMEOUT = 10     # 秒：nvidia-smi 卡住时不拖住整轮冒烟
QUERY_FIELDS = ("utilization.gpu", "memory.used", "memory.total", "memory.free")
# 输出一行的格子数 = 卡名 + QUERY_FIELDS（probe 拼的查询串就是这个名字打头的顺序）
ROW_FIELDS = ("name",) + QUERY_FIELDS

TRUTHY = {"1", "true", "yes", "on", "y"}
GPU_FLAG = "--gpu"


def _env_num(name: str, default: int) -> int:
    """环境变量取数：认不出就用默认，不让一个错字把闸变成 0 阈值（那等于没闸）。"""
    raw = str(os.environ.get(name, "")).strip()
    if not raw:
        return default
    try:
        value = int(float(raw))
    except ValueError:
        return default
    return value if value >= 0 else default


def parse_smi_rows(text: str) -> list:
    """`nvidia-smi --query-gpu=... --format=csv,noheader,nounits` 的文本 → 逐卡字典。

    一行是 5 格：卡名 + 利用率 + 已用 + 总量 + 空闲（查询串里卡名打头，字段跟在后面）。
    认不出的行直接丢：一行坏输出不该让整轮冒烟崩掉，全丢就是「探不到」。
    """
    gpus = []
    for line in str(text or "").splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < len(ROW_FIELDS):
            continue
        name, util, used, total, free = cells[:5]
        try:
            gpus.append({"name": name, "util_pct": int(float(util)),
                         "used_mib": int(float(used)), "total_mib": int(float(total)),
                         "free_mib": int(float(free))})
        except ValueError:
            continue
    return gpus


def probe(runner=subprocess.run, query=None) -> dict:
    """逐卡读 nvidia-smi。取不到给 {ok: False, reason: 原样明细}，不猜空闲。"""
    fields = ",".join(query or QUERY_FIELDS)
    cmd = ["nvidia-smi", f"--query-gpu=name,{fields}", "--format=csv,noheader,nounits"]
    try:
        done = runner(cmd, capture_output=True, text=True, timeout=SMI_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        # 没装 nvidia-smi / 超时 / 起不动：这一层就是「探不到」，明细原样带回去。
        return {"ok": False, "gpus": [], "reason": f"nvidia-smi 跑不起来：{type(exc).__name__}: {exc}"}
    if getattr(done, "returncode", 1) != 0:
        detail = str(getattr(done, "stderr", "") or getattr(done, "stdout", "") or "").strip()
        return {"ok": False, "gpus": [],
                "reason": f"nvidia-smi 退出码 {done.returncode}：{detail[:160]}"}
    gpus = parse_smi_rows(getattr(done, "stdout", ""))
    if not gpus:
        return {"ok": False, "gpus": [], "reason": f"nvidia-smi 输出认不出：{str(done.stdout)[:160]!r}"}
    return {"ok": True, "gpus": gpus, "reason": ""}


def busy_reason(gpus: list, util_max: int | None = None, free_min: int | None = None) -> str:
    """逐卡过两条线：利用率越线、空闲显存不够。全过给空串（= 空闲）。

    阈值不传就现读环境变量（认不出用默认）—— 阈值只在这一层落地，调用方不必自己算。
    """
    util_max = _env_num("NEO_SMOKE_GPU_UTIL_MAX", UTIL_MAX) if util_max is None else util_max
    free_min = _env_num("NEO_SMOKE_GPU_FREE_MIN", FREE_MIN) if free_min is None else free_min
    for gpu in gpus:
        util = int(gpu.get("util_pct", 0))
        free = int(gpu.get("free_mib", 0))
        if util >= util_max:
            return f"{gpu.get('name') or 'GPU'} 利用率 {util}% ≥ {util_max}%"
        if free < free_min:
            return f"{gpu.get('name') or 'GPU'} 空闲显存 {free} MiB < {free_min} MiB"
    return ""


def gpu_requested(argv=None, env=None) -> bool:
    """生成判据要不要跑：`--gpu` 参数，或环境变量 `NEO_SMOKE_GPU`。默认不跑。"""
    env = os.environ if env is None else env
    if GPU_FLAG in list(argv or []):
        return True
    return str(env.get("NEO_SMOKE_GPU", "")).strip().lower() in TRUTHY


def gate(argv=None, env=None, probe_fn=None) -> dict:
    """冒烟脚本要的结论：{want, run, note}。

    want = 请求跑生成；run = 请求了 **且** 探到空闲；note = 上屏那一行原话。
    """
    probe_fn = probe_fn or probe
    want = gpu_requested(argv, env)
    if not want:
        return {"want": False, "run": False,
                "note": "出图/出片判据本轮不跑（自动冒烟不占 GPU）；手动端到端加 " + GPU_FLAG}
    try:
        got = probe_fn()
    except Exception as exc:  # 探针自己炸了也是「探不到」：闸不许把冒烟脚本带崩
        got = {"ok": False, "gpus": [], "reason": f"探针抛了：{type(exc).__name__}: {exc}"}
    if not isinstance(got, dict):
        got = {"ok": False, "gpus": [], "reason": f"探针回的形状不认识：{type(got).__name__}"}
    gpus = got.get("gpus") or []
    if not got.get("ok"):
        return {"want": True, "run": False,
                "note": f"{GPU_FLAG} 已请求，但探不到 GPU 状态 → 生成判据 SKIP：{got.get('reason')}"}
    reason = busy_reason(gpus)
    if reason:
        return {"want": True, "run": False, "note": f"GPU 忙 → 生成判据 SKIP：{reason}", "gpus": gpus}
    cards = " · ".join(f"{g.get('name')} 利用率 {g.get('util_pct')}% 空闲 {g.get('free_mib')} MiB"
                       for g in gpus)
    return {"want": True, "run": True, "note": f"GPU 空闲 → 跑生成判据：{cards}", "gpus": gpus}
