"""引擎统一异常（叶子层）：engine 与 parts 共用同一异常类型，不产生依赖边。

见 docs/architecture.md §2。这条是 R3（下层不得 import 引擎）的解药：
`lora_q21.py` 曾因需要 `EngineError` 而 import `engine.families.base`，形成引擎 ↔ 零件环。
"""


class EngineError(RuntimeError):
    """引擎统一错误：带 code。服务端映射成 400/404，Neo-Studio 按 code 决定提示文案。

    `details` 是结构化补充（显存账、文件档不吻合的 markers/文件名等）：message 给人读，
    details 给机器读，随作业快照与 HTTP 响应体落盘，不塞进 message 里让调用方再解析字符串。
    """

    def __init__(self, code, message, details=None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.details = dict(details or {})
