> **中文**（本文，主档）· **English**: [packaging.en.md](packaging.en.md)

# 打包发布（NSIS + 便携 + 随包引擎）

> 二级文档：`studio/README.md` 的「模块与能力」表只留一行摘要，细节落这一份。
> 最终用户口径见仓库根 [docs/INSTALL.md](../../docs/INSTALL.md)。

## 产物形态

`cargo tauri build` 出两种形态，共用同一份 staging 资产：

| 形态 | 产物 | 说明 |
| --- | --- | --- |
| NSIS 安装器 | `Neo Studio_<版本>_x64-setup.exe` | 装进 `%LOCALAPPDATA%\Programs\Neo Studio`，数据落安装目录下的 `data/` |
| 便携包 | `NeoStudio-portable.zip` | exe 放哪个盘，数据就跟哪个盘（`<exe 目录>/data`） |

NSIS **自含**：Tauri resources 把 `host/`、`runtime/`、`engine/`、`web/`、`skills/`、`plugins/`
落到 exe 旁——装机不再依赖仓库路径，与便携形态同一份 staging。

## A1 随包引擎分发

两种形态同带：

- `engine/`：源码 + `pyproject.toml` + `gpu-deps.txt`（钉版清单）
- `runtime/python/`：可移植 CPython，打包时过能力闸（`--version` ≥3.10 + venv + pip 实跑）

首跑时 setup 在 `<数据根>/engine-env` 建 venv 并装依赖：

- **显式失败可重试**，不静默降级；失败原因原样上屏。
- 装好后引擎**自动重试**接上新环境（`failed → restart`），用户点完安装不必重启应用。
- `resolvePython` 自动探测档命中；基底文件被清理或基底升级致版本错位 → 判 `failed` 并给 setup
  重试入口，setup 可换一枚可用 Python 作基底重建（不必手删环境）。

## 构建入口

```powershell
powershell -File studio\packaging\build.ps1          # 五段：前端+宿主 → staging → Tauri → 便携 → 收集
```

产出落 `studio/dist/`：安装器 + `NeoStudio-portable.zip` + `dist/portable/` 目录。

> `tauri.conf.json` 的 `beforeDevCommand` / `beforeBuildCommand` 以仓库根为工作目录，
> 所以 `tauri:dev` / `tauri:build` 必须从仓库根调用。

## 发布通道

`.github/workflows/release.yml`：`v*` tag → 打包 → GitHub Release，notes 双语（取 CHANGELOG 主档与镜像）。
幂等——tag 前移会重跑并覆盖上传附件。

CI 另有 `build.yml` 三 job：`web-build`（ubuntu）/ `host-tests`（**windows-latest**）/ `desktop-windows`。
`main` 分支保护要求这三枚全绿；管理员直推可绕过，PR 受闸。

## 签名

本版**不签名**（B1）。SmartScreen 会拦首次运行——「更多信息 → 仍要运行」的绕行步骤写进
安装文档与 Release 说明，不藏。