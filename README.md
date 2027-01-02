> **中文**（本文，主档）· **English**: [README.en.md](README.en.md)

# neolab

[![License](https://img.shields.io/github/license/neoneo-ai/neolab)](LICENSE)
[![Release](https://img.shields.io/github/v/release/neoneo-ai/neolab)](https://github.com/neoneo-ai/neolab/releases)
[![Build](https://github.com/neoneo-ai/neolab/actions/workflows/build.yml/badge.svg)](https://github.com/neoneo-ai/neolab/actions/workflows/build.yml)

![Neo Studio 首页——意图卡页，「引擎在线」一目了然](docs/assets/screenshot-home.png)

自研图像/视频生成引擎与其桌面端，**一个仓库、两个包**：

| 子树 | 包 | 是什么 |
| --- | --- | --- |
| [`engine/`](engine/README.md) | `neolab`（Python ≥3.10） | 引擎本体：safetensors header 解剖与量化挂载、家族注册表（minimax_h3 / krea2 / qwen21 / moss / z_image）、出图出片、CLI 与常驻 HTTP 服务。**家族中立**（R1）、零 ComfyUI（R2） |
| [`studio/`](studio/README.md) | Node/TS 宿主（`host/`）+ Tauri 2 桌面壳 + Vite/TS 前端 | 桌面端与 Web 端：Node 宿主拉起引擎 HTTP 子进程（窗口先出、引擎后台起），首页 / 出图 / 出片 / 编辑 / 画布 / 素材库 / 模型库 / 任务中心 / 设置（Python 服务栈已于阶段 2 退役） |

模型资产全部在模型根（`--model-root` > `NEO_MODEL_ROOT` > 派生缺省 `<仓库根>/models`，自动建；
不特判盘符），仓库只存路径索引、不复制大文件。
许可 Apache-2.0；只 import Apache/BSD 库，不 import、不复制 Unsloth Studio 的 AGPL 源码。

## 能做什么

- **出图**：文生图、多图编辑、图生图、局部重绘（带 mask）、机位、融合、换头 / 换身、扩图、姿势控制。
- **出片**：双流视频、首尾帧锚点、帧网格；tela / ComfyUI 外部家显式选（永不自动路由）。
- **批量**：`batch_video`（N 镜共用会话，TE/DiT 驻留）、`batch_image`（一批 prompts/seeds/refs）。
- **画布 / 故事板**：拆镜头、分镜图、逐行成片、配方桥；故事板续接记录逐镜落盘。
- **Agent**：MCP 工具链（读 / 生成 / 写三档闸 + 审计）+ 应用内自主 agent 循环。
- **模型库**：逐件明账（本机有 / 缺），缺的给取件入口；模型根可放任意盘。
- **LLM 链**：提示增强、图片 / 视频反推、故事板、自由对话（OpenAI 兼容端点）。
- **形态**：Tauri 2 桌面壳（Windows）+ 浏览器直连 / 局域网配对；界面中英双语（随系统语言）。

## 快速开始（最终用户）

1. 到 [Releases](https://github.com/neoneo-ai/neolab/releases) 页下载最新安装包
   `Neo Studio_*_x64-setup.exe`（或便携版 `NeoStudio-portable.zip`）。
2. 运行。本版未签名 —— SmartScreen 拦「未知发布者」属预期，点「更多信息 → 仍要运行」。
3. 首次启动会显式安装引擎环境（随包 Python 建隔离环境，约 3GB 下载，进度可见）——
   不需要你自己配 Python；装好后引擎自动接上，不必重启。
4. 模型根自动建（安装目录同级 `models/`）；模型库页逐件取件。
5. 出图 / 出片。

完整步骤、系统要求、更新与卸载见 [`docs/INSTALL.md`](docs/INSTALL.md)。

## 界面

| 出图页 | 出片页 |
| --- | --- |
| ![出图页](docs/assets/screenshot-image.png)<br>结果区载入最近一发 krea2 产物（狐狸）；底部生成条（家族 / 尺寸 / 步数 / 提示词）。 | ![出片页](docs/assets/screenshot-video.png)<br>MiniMaxH3 + VDN 加速；文生视频 / 首尾帧 / 参考，底部生成条。 |

## 生成样例

以下为引擎真实产物，未修图：

| krea2 文生图 512×512 | qwen21 参考编辑 512×512 |
| --- | --- |
| ![krea2 文生图](docs/assets/sample-t2i-krea2.png) | ![qwen21 参考编辑](docs/assets/sample-ref-edit-qwen21.png) |

minimax_h3 出片（1280×704 · 5.2 秒）——[下载 mp4](https://github.com/neoneo-ai/neolab/raw/main/docs/assets/sample-video-minimax-h3.mp4)：

![minimax_h3 出片循环预览](docs/assets/sample-video-minimax-h3.gif)

### 动作与快速运动

打斗与快速运动是扩散视频最容易塌的两类场面。下面六条是 Singularity ref2va 模型一次批量
实跑的真实产物（832×480 · 3 秒 · 带音轨），未修图；`motion` 是引擎逐发回的运动指标。

| 道场对练（motion 0.66） | 雨夜屋顶剑斗（motion 0.96） |
| --- | --- |
| ![道场对练](docs/assets/sample-action-dojo-spar.gif) | ![雨夜屋顶剑斗](docs/assets/sample-action-sword-duel.gif) |

| 起跑爆发（motion 0.98） | 压弯摩托 |
| --- | --- |
| ![起跑爆发](docs/assets/sample-action-sprinter.gif) | [摩托压弯 mp4](https://github.com/neoneo-ai/neolab/raw/main/docs/assets/sample-action-motorcycle.mp4) |

另有人天台跑酷与同步街舞两条，见
[engine 样例账](engine/docs/samples.md#动作与快速运动singularity-模型)。

## 命令行入口

解释器 = 仓库根 `.venv`（`scripts/setup_venv.ps1` 创建，只服务引擎；Studio 后端是 Node 宿主，见 `studio/README.md`）；
下文裸 `python` 均指它或激活后的解释器。

引擎（详细参数面见 [`engine/docs/engine_api.md`](engine/docs/engine_api.md)）：

```powershell
python -m neolab.core manifest --pretty          # 或 console script：neolab
python -m neolab.core image --prompt "…" --size 1024x1024 --steps 8 --brief
python -m neolab.core serve --port 8765          # 常驻服务；客户端模式加 --base-url
```

stdout 恒为一份 JSON、进度走 stderr、成败看退出码（0 成功 / 2 入队前被拒 / 3 作业失败 / 4 超时 / 5 连不上 / 130 Ctrl-C）。

Studio（在 `studio/` 下跑，细节见 [`studio/README.md`](studio/README.md)）：

```powershell
cd studio
pwsh -File scripts\dev-web.ps1                     # 构建 + 起服务 → http://127.0.0.1:8765/
pwsh -File scripts\dev-web.ps1 -Dev                # 加 vite 热更新 → :5173
npm run tauri:dev                                  # 桌面壳全链路
```

## 读顺序

1. [`AGENTS.md`](AGENTS.md) —— agent 工作口径（读顺序、硬规则、测试口径）
2. [`RUNTIME.md`](RUNTIME.md) —— 解释器映射（仓库自有 `.venv`）、安装口径、端口表、GPU window 纪律
3. [`engine/docs/architecture.md`](engine/docs/architecture.md) —— 分层与依赖方向唯一权威（R1–R8）
4. [`docs/merge-plan.md`](docs/merge-plan.md) —— 本仓库由 neo-engine-lab + Neo-Studio 合并而来的执行计划与验收录档

## 安装与镜像

- 安装指南（最终用户）：[`docs/INSTALL.md`](docs/INSTALL.md)（中文）/ [`docs/INSTALL.en.md`](docs/INSTALL.en.md)（英文）
- 更新日志：[`CHANGELOG.md`](CHANGELOG.md) / [`CHANGELOG.en.md`](CHANGELOG.en.md)
- 英文镜像：[`README.en.md`](README.en.md) —— 约定：**改中文用户面文档同轮更新英文镜像**