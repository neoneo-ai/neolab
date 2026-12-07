"""Neo 引擎层（M6-P0/P1）：家族中立的图像生成内核。

硬约束：`core/` 运行时不得出现家族名（家族声明住兄弟包 `families/`），也不得 import ComfyUI。
加一个家族 = 新增一个 `families/<id>.py` 并 `register()`，核心零改动。

显存政策（24G 卡的账）：量化权重装载时 caching allocator 会保留远超常驻的段，
分阶段装载 + `expandable_segments` 是实测唯一能同时塞下 TE/DiT/VAE 的组合。
这里在 torch 初始化 CUDA 之前设环境变量（脚本 import 本包即生效）。
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from neolab.core.api import EngineAPI

__all__ = ["EngineAPI"]
