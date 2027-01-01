> **中文**（本文，主档）· **English**: [CHANGELOG.en.md](CHANGELOG.en.md)

# 更新日志

本文件记录 neolab 的面向用户变更。版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

英文镜像：[CHANGELOG.en.md](CHANGELOG.en.md)。约定：**改中文用户面文档同轮更新英文镜像**（本条与镜像档头部同载）。

## [0.1.0] - 2026-12-31

首个公开发布。发布工程收口：文档与许可补档、随包引擎环境分发（A1）、双语镜像（B 口径）、
发布通道（`v*` tag → GitHub Release）。

### 引擎（engine/，包 `neolab`，Python ≥3.10）

- **家族覆盖**：minimax_h3（t2va / fl2va / ref2va / VDN 插件 / pi-H3 蒸馏）、krea2（T2I）、
  qwen21（T2I / 参考编辑 / 扩图 / 局部编辑）、moss（preview）、z_image（T2I，三档 DiT 装载）。
- **VDN-H3 R3 GPU 验收通过**（overall=true，4 腿 baseline/parity/full/standard+turbo，峰值 7.2–14.5 GiB；
  证据归档见 `engine/reports/index.md`，`gpu_accept_vdn.json` 未入库、验收脚本在打包机 temp）。
- **批量出片 / 批量出图**：`batch_video`（N 镜共用会话，TE/DiT 驻留、settle 一次；实测干净环境 2.55×）
  与 `batch_image`（prompts/seeds/refs 一批）；故事板续接记录（continuation record）逐镜落盘。
- **catalog 收口**：krea2 / z_image / qwen21 直链源补全（双源核实）、官方 H3 ref2va 剪枝档独立条目、
  反量化收口（能直挂就不展开）、tokenizer 进 catalog 角色。
- **可移植模型根**：派生缺省 `<仓库根>/models`（自动建、不特判盘符）+ `--model-root` 显式参数；
  全仓文档与脚本去盘符。
- **serve 弹性**（闲置让卡）与旋钮目录（`neolab knobs` 打全表，参数面为唯一真源）。
- **CLI 口径**：stdout 恒一份 JSON、进度走 stderr、退出码 0/2/3/4/5/130。

### Studio（studio/，Node/TS 宿主 + Tauri 2 桌面壳 + Web 前端）

- **阶段 2：Python 服务栈退役**，后端为 Node/TS 插件式宿主（`host/`，Cordis 微内核）；
  引擎以 HTTP 子进程拉起（窗口先出、引擎后台起）。
- **Agent 面**：MCP Streamable HTTP（49 枚工具，读/生成/写三档闸 + 审计）+ agent 循环（程序内自主，
  会话/动作协议/SSE 步骤流）+ 随包技能（storyboard_craft / director_craft / gen_preset_craft）。
- **批量出片接线**：故事板镜头行 → 单条 batch 作业；画布故事板节点（拆镜头 / 分镜图 / 逐行成片 / 配方桥）。
- **LLM 链**：五条链（增强 / 图片反推 / 视频反推 / 故事板 / 自由对话）走 OpenAI 兼容端点；
  LLM 显存窗口（auto/elastic/unload 三档，作业前腾卡、终态恢复）。
- **打包发布**：NSIS 安装器 + 便携包；CI（host 测试 / web 构建 / Windows NSIS 三 job）。
- **界面双语**：浏览器缺省随系统语言（非中文环境英文镜像全字典）。

### 发布工程（本条）

- 仓库根补 `LICENSE`（Apache-2.0 全文）与本 `CHANGELOG.md`。
- 英文镜像三枚：`README.en.md` / `CHANGELOG.en.md` / `docs/INSTALL.en.md`（与中文主档互挂链）。
- 新增面向最终用户的安装文档 `docs/INSTALL.md`（系统要求 / 首跑引擎环境安装 / SmartScreen 绕行 / Web 端）。
- 引擎随包分发（A1）：便携包带 engine 源码与可移植 Python 运行时，首跑显式装引擎依赖，
  缺环境显式落码、不静默降级。
- 发布通道：`.github/workflows/release.yml`（`v*` tag → 打包 → GitHub Release，双语 notes）。
- NSIS 安装器自含（Tauri resources：host/、runtime/、engine/、web/、skills/、plugins/ 落 exe 旁）——
  装机不再依赖仓库路径，与便携形态同一份 staging 资产。
- 引擎环境自愈：解释器在盘但跑不动（基底文件被清理）或基底升级致版本错位 → 判 failed 并给
  setup 重试入口；setup 可换一枚可用 Python 作基底重建（不必手删环境）。
- 桌面壳破图修复：素材/配方直链的握手 token 折进查询参数（恒一个 `?`）——此前双 `?` 把末位
  参数与 token 粘死，媒体路由校验不过 400，壳形态（有 token）满屏破图。
- 随包 Python 钉版 3.12.10 → 3.13.15（对齐系统 launcher 档；能力闸仍是契约）。
- 壳的模型根与引擎根缺省留空串：壳不钉盘符，宿主侧派生缺省接住（模型根 = 安装目录同级
  `models/`，自动建）——新机器开箱即用，与全仓可移植口径一致。
- 首跑 setup 装好后引擎自动重试一发（failed → restart）：用户点完安装不必重启应用。
- 设置「外部提供方」按家拆 tab：tela / ComfyUI 各成一档（预设引导页步内 tab 同一形态），
  每档只摆那家的格与状态行 —— 不再六格一摊平铺。
- 引擎环境装中进度条：分段报（基底解释器 → 虚拟环境 → torch → 引擎依赖 → 落定），
  段名 + 已用时长 + pip 明细尾如实上屏；pip 管输出口径无字节级百分比，不假造百分比（诚实账）。
- 版本更新机制（host 驱动）：设置 → 关于 里检查更新（GitHub 最新 release 与本机版本比对，
  失败显式码不静默）；桌面壳内「下载并更新」（下载 → 静装 → 自动重启），浏览器直连交系统
  浏览器下载安装包；启动静检有新版本落一条提示。仓库私有且无 `NEO_GITHUB_TOKEN` 时显式报
  update_repo_unreachable（预期，不假装）。
- 手机档适配：顶栏在窄屏折两行（品牌与状态一行、页签条独占整幅一行）——此前页签条被挤到
  102px（八枚要 419px），只剩两枚看得见；折行后拿到整幅 370px。触摸档点击面按类别抬起：
  主行动 44px、其余按钮与表单控件 40px 起（复选 / 单选 / 滑杆除外），图标小钮宽度跟着补。
  出图 / 出片页输入卡的行动行独占一行靠右 —— 此前芯片折行把主行动顶到参数堆正中。
- 本版**不签名**（B1）：SmartScreen「更多信息 → 仍要运行」写进安装文档与 Release 说明。

[v0.1.0]: https://github.com/neoneo-ai/neolab/releases/tag/v0.1.0