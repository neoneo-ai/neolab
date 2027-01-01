> **中文**（本文，主档）· **English**: [isolation.en.md](isolation.en.md)

# 与原版 Neo-Studio 的隔离

用户要求「独立于原版，避免混淆」。逐条钉死，任何一条重叠都算污染。

| 维度 | 原版 ComfyUI-Neo-Studio | 本项目 Neo-Studio |
| --- | --- | --- |
| 代码位置 | [neoneo-ai/comfyui-neo-studio](https://github.com/neoneo-ai/comfyui-neo-studio) | 本仓 [neoneo-ai/neolab](https://github.com/neoneo-ai/neolab)（`studio/` 子树） |
| 定位 | ComfyUI 插件 + 插件启动器 | **引擎桌面端 + Web 端**（无插件形态） |
| 内核 | ComfyUI（8188）+ 桌面离线服务（8188+3 = 8191） | **neolab 引擎（8765）**，零 ComfyUI |
| 桌面框架 | pywebview + WebView2（Python） | **Tauri 2（Rust）+ WebView2** |
| 前端 | `studio/web/`（ComfyUI 扩展机制加载，带 shim 层） | `web/`（Vite + TS 从零写，只对接引擎契约） |
| 单实例锁 | `Local\Neo.Studio.SingleInstance` | `Local\Neo.Studio.Desktop.SingleInstance` |
| 数据根 | 插件数据根 / `%APPDATA%\Neo Studio` | `%APPDATA%\Neo-Studio-Desktop` |
| 插件目录 | 同步进 `ComfyUI/custom_nodes` | **完全不碰 `custom_nodes`** |
| 节点注册 | `NODE_CLASS_MAPPINGS`（Neo 系列节点） | 无（不是 ComfyUI 插件） |
| 打包 | PyInstaller（`Neo-Studio.spec` + `build_studio_exe.ps1`） | `cargo tauri build`（NSIS + 便携 exe） |
| 引擎依赖 | 需 ComfyUI 的 python 解释器 | 独立 venv（引擎 pyproject 为准） |
| 包名 | `comfyui-neo-studio`（ComfyUI Registry） | `neo-studio`（不进 Registry） |
| Tauri 标识 | — | `ai.neoneo.neostudio` |

## 三条硬约束

1. **不 import ComfyUI 运行时**：`comfy.*` / `comfy_extras.*` / `folder_paths` / `nodes` / `server` 全禁。
   照引擎的 `tests/test_no_comfy_import.py` 口径，本项目补一条同构单测。
2. **不写 `custom_nodes`**：本项目没有插件形态，与 F 盘整合包零交集。
3. **端口不重叠**：不占 8188 / 8191。引擎默认 8765，被占时顺延。

## 共存验收

- 原版桌面端与本项目桌面端**可同时运行**（锁名不同、端口不同、数据根不同）。
- 本项目卸载 = 删 `D:\Work\projects\Neo-Studio` + `%APPDATA%\Neo-Studio-Desktop`，
  对原版无任何影响（不碰 `custom_nodes`、不碰 8188/8191、不碰 `%APPDATA%\Neo Studio`）。
