"""Z-Image 零件（M-Z1）：Lumina/NextDiT 骨架 + Qwen3-4B 条件塔 + Flux.1 AE + LoRA 注入。

按**模型资产**分组（`parts/__init__.py` 的口径），零件之间不互相 import（R7）：
AE 的 Flux.1 解剖与 `parts/flux2/ae.py` 的 Flux2 解剖是两套（16 通道 + 无潜空间 BN vs
32 通道 + 潜空间 BN），共用只发生在家族层。
"""
