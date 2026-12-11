"""逐段墙钟（计时账）：一发作业里每一段吃了多少秒，既要能上屏，也要能落日志复盘。

三条口径：
1. **不碰数值路径**：只在阶段/装载边界打点，前向、量化、装载本身一行不改；
2. **一段一条、按发生顺序**：异常段也记（失败的那一发看得见「卡在哪一段」），同名段不去重；
3. **没有 collector 就是空操作**：`span(options, name)` 在 `options` 里没有 collector 时
   直接穿过 —— 家族/阶段被测试直接调用时一行不用改。

用法（阶段机）：
    timing = Timing()
    options = {..., TIMING_OPTION: timing}
    with timing.span("load.condition_load"):
        ...
    timing.spans            # [{"name": "load.condition_load", "seconds": 0.42}]
    timing.as_dict()        # {"spans": [...]}
"""
import time
from contextlib import contextmanager

# options 里放 collector 的那把键：家族只看这一把，不认别的字段
TIMING_OPTION = "_timing"


class Timing:
    """一发作业的计时账：`spans` 有序，单位秒（3 位小数）。

    可选 `perf`（perflog.PerfLog 同形对象，鸭子类型不 import）：每记一段同步落一行
    stderr —— 账本与实时日志是同一本账的两个出口（sidecar/spans 与 stderr）。
    """

    def __init__(self, perf=None):
        self.t0 = time.perf_counter()
        self.spans = []
        self.perf = perf

    def add_span(self, name, seconds):
        seconds = round(float(seconds), 3)
        self.spans.append({"name": str(name), "seconds": seconds})
        if self.perf is not None:
            self.perf.stage(name, seconds)

    @contextmanager
    def span(self, name):
        """阶段级打点：异常也记账（再照常抛出，计时不能把失败吞成成功）。"""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add_span(name, time.perf_counter() - start)

    def as_dict(self):
        return {"spans": [dict(item) for item in self.spans]}


def collector(options):
    """从 options 里取 collector：没有（家族被直接调用 / 老调用面）就是 None。"""
    if isinstance(options, dict):
        return options.get(TIMING_OPTION)
    return None


@contextmanager
def span(options, name):
    """给不持有 `Timing` 的调用面用：有 collector 就记一段，没有就穿过。"""
    timing = collector(options)
    if timing is None:
        yield
        return
    with timing.span(name):
        yield
