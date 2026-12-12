"""Neo 引擎层（M6-P0/P1）：家族中立的核心内核。

硬约束：`core/` 运行时不得出现家族名（家族声明住兄弟包 `families/`），也不得 import ComfyUI。
加一个家族 = 新增一个 `families/<id>.py` 并 `register()`，核心零改动。

显存政策（24G 卡的账）：量化权重装载时 caching allocator 会保留远超常驻的段，
分阶段装载是实测能同时塞下 TE/DiT/VAE 的路径。这里在 torch 初始化 CUDA 之前设
环境变量（脚本 import 本包即生效）。

`expandable_segments` 在 Windows 不被支持（torch 告警后回退原生 caching allocator，
仓库 spike 记录多条实证），本机实际生效的是原生段 + 分阶段装载。2026-12-12 对照
（reports/perf/h3_video_bench_20261212-164817.json）：切 `backend:cudaMallocAsync`
池不缩（reserved 22176 vs 原生 22000）、采样期 free 仍 0.0、步时反而更慢且不稳
（2.74-3.72 vs 2.69-2.76 s/步）——分配器后端不是整副驻留溢页的瓶颈；24G 卡上
门禁的 partial residency（让权重换物理头寸）才是正解（证据 h3_video_bench_
20261212-141854 / -150458）。
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from neolab.core.api import EngineAPI

__all__ = ["EngineAPI"]
