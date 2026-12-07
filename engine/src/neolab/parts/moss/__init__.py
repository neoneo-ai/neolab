"""MOSS 家族件（M10 spike）：全部是 header 级键位/形状事实，不载权重、不要 GPU。

`keymap` = DiT 解剖与融合切片事实，`te` = Qwen3.5 文本塔解剖，`vae` = Flux2 系 VAE 解剖，
`lora` = LoRA 尾巴与键表。家族插件在 `engine/families/moss.py`。

依赖边界（`docs/architecture.md`）：parts/* 不 import engine.*、不 import ComfyUI、
不打开权重（`read_header` 只读 8 字节长度 + JSON 头）。
"""
