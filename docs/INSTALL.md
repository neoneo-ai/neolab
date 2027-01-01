# 安装指南（最终用户）

> **中文**（本文）· **English**: [INSTALL.en.md](INSTALL.en.md)

> 镜像约定：本档的英文镜像是 [`INSTALL.en.md`](INSTALL.en.md)。改本档同轮改镜像。
> Mirror convention: change this file and [`INSTALL.en.md`](INSTALL.en.md) in the same commit.

neolab 桌面端（Studio）随包分发引擎源码与可移植 Python 运行时：装好桌面端后，首次启动会显式安装
引擎依赖（约 3GB 下载），不需要你自己配 Python 环境。

## 系统要求

| 项 | 要求 | 说明 |
| --- | --- | --- |
| 操作系统 | Windows 10 / 11（x64） | — |
| GPU | NVIDIA 显卡 | 引擎走 torch CUDA 档（当前随包基线 torch 2.16 + CUDA 13.2） |
| 驱动 | NVIDIA 驱动 ≥ 580 系（CUDA 13.x 兼容档） | 驱动过旧 = 引擎显式失败，不假装支持 |
| 显存 | ≥ 8GB 可用（int8 码制实测峰值 7.2–14.5 GiB 一档） | 更大模型（32GB 级 int8 基座）建议 24GB+ |
| 内存 | ≥ 32GB（宿主内存装不下时引擎按 RAM 闸显式落码） | — |
| 磁盘 | 安装包 ~0.5GB + 引擎环境装定 ~5GB + 模型资产（按 catalog 清单逐件取件） | 模型根可放任意盘（见下） |

## 安装形态（二选一）

### A. NSIS 安装器（推荐）

1. 到 [Releases](https://github.com/neoneo-ai/neolab/releases) 页下载最新安装包
   （`Neo Studio_*_x64-setup.exe`），双击运行。
2. 按向导完成安装（默认装到用户可写目录；数据目录默认 = 安装目录下的 `data/`，可在设置页改）。
3. 首次启动见下节「首跑引擎环境安装」。

### B. 便携版

1. 下载 Release 附件 `NeoStudio-portable.zip`，解压到任意可写目录（解压后目录内含
   exe、`host/`、`web/`、`plugins/`、`skills/`、`runtime/`、`engine/`）。
2. 双击 exe 启动。数据目录默认 = exe 所在目录（便携 exe 放哪个盘，数据就跟哪个盘）。

> 便携版解压后请连同 `启动说明.txt` 一起阅读（中英双语，随包生成）。

## 首跑引擎环境安装（A1 口径）

随包带可移植 Python 运行时（`runtime/python/`）与引擎源码（`engine/`）。首次启动时：

1. 宿主检测到 `<数据根>/engine-env` 缺失或半成品 → 弹出引擎环境安装提示（显式，不静默降级）。
2. 点确认后：用随包 Python 在 `<数据根>/engine-env` 建虚拟环境，按钉版清单
   （`engine/gpu-deps.txt`）安装引擎依赖 —— 约 3GB 下载，进度可见。
3. 装完引擎解释器自动命中（宿主自动探测 `<数据根>/engine-env`，不写设置键），
   且引擎自动重试一发接上新环境 —— **不必重启应用**。

**失败与重试**：网络中断 / 超时 / 安装报错都是显式失败码上屏（沿 `engine_import_failed` 纪律），
不会假装就绪；重试 = 再点一次 setup，半成品环境会被清掉重装。

## 更新

设置 → 关于 → 「版本更新」段：

- **检查更新**：对照 GitHub 最新 release 与本机版本；查不动时显式落码（`update_repo_unreachable` /
  `update_check_failed`），不静默。
- **桌面壳内更新**：点「下载并更新」→ 下载安装包 → 应用自动静装并重启（安装壳等应用退出后才装，
  不碰正在用的文件；重启即新版）。
- **浏览器直连**：没有壳内编排 —— 点「去下载新版本」交系统浏览器，下载并运行安装包即可。
- **启动静检**：有新版本时落一条提示指路「关于」档；离线 / 查不动时静默，不打扰。

仓库公开后检查无需 token；私有仓需 `NEO_GITHUB_TOKEN`（凭据类环境变量，不进参数面）。
更新只换程序文件，`data/`（设置 / 引擎环境）与模型根不动。

## 模型根与取件

- 模型资产全部在**模型根**：缺省 = 安装目录同级 `models/`（派生、自动建、不特判盘符）；
  设置页「模型根」可改（改后重启生效）。环境变量 `NEO_MODEL_ROOT` 同效。
- 模型库页逐件明账：catalog 每条标「本机有 / 缺」，缺的行给取件入口（选择后下载）。
- 仓库只存路径索引，不复制大文件。

## 引擎解释器覆盖（可选）

缺省链（高优先在前）：环境变量 `NEO_STUDIO_PYTHON` > 设置键「引擎解释器」>
自动探测 `<数据根>/engine-env/Scripts/python.exe`（首跑 setup 的产物）> 仓库 `.venv` > PATH。
覆盖方式：

1. 环境变量 `NEO_STUDIO_PYTHON`（临时指到别的环境）；
2. 设置页「引擎解释器」键（持久覆盖）。

## SmartScreen 绕行（本版未签名）

本版安装包与 exe **未做代码签名**。Windows SmartScreen 首次运行会拦：

1. 出现「Windows 已保护你的电脑」时点 **「更多信息」**；
2. 点 **「仍要运行」**；
3. 之后不再询问。

签名证书采购在发布后再议；不影响功能，只影响首启提示。

## Web 端（开发/局域网用法简述）

在仓库根（或 `studio/` 同级环境）跑：

```powershell
pwsh -File scripts\dev-web.ps1               # 构建 + 起服务 → http://127.0.0.1:8765/
pwsh -File scripts\dev-web.ps1 -Dev          # 加 vite 热更新 → :5173
pwsh -File scripts\dev-web.ps1 -Listen lan   # 局域网监听 → 出手机配对二维码
pwsh -File scripts\dev-web.ps1 -Smoke        # 三条冒烟全跑
pwsh -File scripts\dev-web.ps1 -Stop         # 收摊
```

服务 = Node 宿主自托管 `web/dist`；浏览器直连不需要 token，手机/局域网走配对页
`/pair?token=…`（一次性令牌）。端口被占会顺延（8766..8770），脚本从日志读实际端口打出来。
界面语言随浏览器系统语言（非中文环境自动英文）。

## 卸载 / 迁移

- **迁移** = 挪 `data/` 一个目录（设置页只有一个「数据目录」旋钮，留空 = 回安装目录默认）；
  模型根独立于 `data/`，挪模型根 = 改设置键或 `NEO_MODEL_ROOT`。
- **卸载** = 删安装目录 / 解压目录；引擎环境（`<数据根>/engine-env`，~5GB）不随删，重装机后
  首跑 setup 会重建。