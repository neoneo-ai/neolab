> **中文**（本文，主档）· **English**: [README.en.md](README.en.md)

# neolab 引擎（engine 子树）

**不启动 ComfyUI，直接出图出片。** 用公开 diffusers + comfy_kitchen 加载模型根里现存的量化模型，
一条命令一次生成；stdout 恒一份 JSON、进度走 stderr、成败看退出码——给 agent 用，也给人用。

结论用于校准「自研 vs Unsloth 集成 vs sd.cpp 子进程」的选型。

| ![krea2 文生图](../docs/assets/sample-t2i-krea2.png) | ![qwen21 参考编辑](../docs/assets/sample-ref-edit-qwen21.png) |
| --- | --- |
| krea2 文生图 512×512 | qwen21 参考编辑 512×512 |

![minimax_h3 出片循环预览（1280×704 · 5.2 秒）](../docs/assets/sample-video-minimax-h3.gif)

——[下载 mp4](../docs/assets/sample-video-minimax-h3.mp4)

文档导航在 [`docs/index.md`](docs/index.md)（分层 + 模块 → 代码 → 文档 → 证据）；
验收证据按模块归档，索引在 [`reports/index.md`](reports/index.md)；
agent 任务式 cookbook 在 [`skills/neolab/SKILL.md`](skills/neolab/SKILL.md)
（Kilo 经根 `kilo.json` 的 `skills.paths` 自动加载）。
里程碑编号已废弃（`.clinerules/env.md`：「直接基于功能模块命名」），
旧 M1…M10 / M-Z1 名 → 新模块路径的对照表在 `reports/index.md` §3。

## 模块地图

| 模块 | 代码 | 职责 | 状态 | 权威文档与证据 |
| --- | --- | --- | --- | --- |
| 量化与挂载基座 | `src/neolab/quant/` | safetensors header 解剖、量化签名规则、挂载 4 原语、sidecar、model_index、dequant、gguf。**不含任何模型知识** | 完成（header 分类 + ComfyUI→diffusers keymap 覆盖率 100%） | [`architecture.md`](docs/architecture.md) §2 · [`reports/quant/`](reports/quant/) |
| 引擎核心运行时 | `src/neolab/core/` | 通用运行时：契约 / 注册表 / manifest / 采样生命周期 / 产物 / 串行作业 / aiohttp 服务 / CLI。**家族中立**（R1 执法：核心不写家族名） | 完成（7 条冒烟全 PASS） | [`engine_api.md`](docs/engine_api.md)（契约）· [`session-reuse.md`](docs/session-reuse.md) · [`observability.md`](docs/observability.md) · [`reports/engine-core/`](reports/engine-core/) |
| H3 视频家族 | `families/minimaxh3.py` + `parts/h3/` + `parts/qwen3vl/` | t2va 双流（视频 + 音轨，`17n+5` 帧网格）、fl2va 首尾帧锚点、ref2va 全参考（图 ≤9 / 视频 ≤3 / 音频 ≤3）、TAE 预览、latent 上采样、运镜 LoRA bake、pruned 骨架 + pi-H3 蒸馏 adapter | 完成（判定表 4 条全 PASS；24G 峰值 ≤10 GiB） | [`video-modes.md`](docs/video-modes.md) · [`continuation.md`](docs/continuation.md) · [`distill.md`](docs/distill.md) · [`plato_keys.md`](docs/plato_keys.md) · [`reports/h3/`](reports/h3/) |
| 图像引擎与家族（krea2 / q21） | `families/{krea2,qwen21}.py` + `parts/{krea2,q21}/` | 零 comfy import 出 Krea2 T2I 与 Qwen2.1 的 T2I / 参考编辑 / 扩图 / 局部编辑 / 控制图直连；对 diffusers 同权重参照逐步潜变量对账；LoRA 注入 | 完成（bf16 全步逐位同；int8 2304 token 达标） | [`engine_api.md`](docs/engine_api.md) · [`lora.md`](docs/lora.md) · [`reports/images/`](reports/images/) |
| MOSS-Image 家族 | `families/moss.py` + `parts/moss/` | 识别面（签名 / cfg 反解 / LoRA 配对 / 解析期验宽）+ DiT 骨架与装载 + T2I 主路前向 + Qwen3.5 条件塔接线 + LoRA 注入 + Flux2 AE builder | **进行中·preview**（本机全验真，卡在参图条件面 `ref_conditioning`） | [`reports/moss/`](reports/moss/) |
| Z-Image 家族 | `families/z_image.py` + `parts/z_image/` | 识别面 + DiT 装载三档 + 主路前向与 9 步 Euler 采样链 + LoRA；TE(Qwen3-4B) 与 AE(Flux.1 16ch) 已接 | 完成（Tier A 528 passed / Tier B PASS；832×1216/9 步 int8 常驻 5.86 GiB·0.367 s/步） | [`z_image.md`](docs/z_image.md) · [`reports/perf/`](reports/perf/) |
| Flux2 | `parts/flux2/ae.py` | 只有 AE 件，**无家族声明**；被 Z-Image 借用 | 零件已备、家族未接 | [`docs/index.md`](docs/index.md) §3 |
| 叶子工具 | `src/neolab/{errors.py,media/,metrics/}` | 参考素材解码、图像指标、共用异常类型（engine 与 parts 共用同一异常，**不产生依赖边**） | 完成 | [`reports/media/`](reports/media/) |
| 驱动与工具 | `scripts/{harness,spike,perf}/` · `tools/` | harness = 进 CI 的冒烟与基准；spike = 一次性驱动（归档、不进门禁）；perf = 性能对标；tools = 开发者工具 | — | [`reports/perf/`](reports/perf/) · [`reports/spike/`](reports/spike/) |
| 桌面壳启动口径 | `core/api.py` · `core/registry.py` · `families/minimaxh3.py` | 引擎根全部可配（`NEO_ENGINE_CACHE` / `NEO_OUT_ROOT`，**不设时逐位保持现状**）+ 启动期不拖官方重件（官方 modular 件改函数内惰性 import） | 完成（同机同解释器 `import neolab.core.api` **5840→1697 ms**、`engine_link.build()` **5480→1627 ms**） | [`../RUNTIME.md`](RUNTIME.md) · [`reports/engine-core/`](reports/engine-core/) |

逐模块的**能力细节**不在这一张表里——架构与依赖方向看 [`architecture.md`](docs/architecture.md)，
**契约**（路由 / 请求体 / 退出码 / 错误码）看 [`engine_api.md`](docs/engine_api.md)，
**机制**看拆分出去的二级文档（[`families.md`](docs/families.md) 家族识别与阶段机 ·
[`lora.md`](docs/lora.md) · [`attn-backends.md`](docs/attn-backends.md) ·
[`distill.md`](docs/distill.md) · [`video-modes.md`](docs/video-modes.md) ·
[`continuation.md`](docs/continuation.md) · [`vram-window.md`](docs/vram-window.md) ·
[`session-reuse.md`](docs/session-reuse.md) · [`model-index.md`](docs/model-index.md) ·
[`observability.md`](docs/observability.md) · [`cli.md`](docs/cli.md)），导航在
[`docs/index.md`](docs/index.md)；**真机样例与实测性能账**看 [`docs/samples.md`](docs/samples.md)，
数值与验收账看 [`reports/`](reports/index.md)。这张表只回答「有哪些模块、在哪、什么状态、去哪儿读」。

架构分层与依赖方向（R1–R8）的唯一权威在 [`docs/architecture.md`](docs/architecture.md)，
`tests/test_architecture.py` 按它执法。

## 命令行入口（agent 工具口径）

`neolab`（console script，重装包后生效）或 `python -m neolab.core`：一条命令 = 一次出图
（`image`）/ 出片（`video`）/ 一次查询（`models` `manifest` `health` `jobs` `job` `cancel` `unload`
`serve`）。stdout 恒为一份 JSON、进度走 stderr、成败看退出码（0 成功 / 2 入队前被拒 / 3 作业失败 /
4 超时且已发取消 / 5 连不上 / 130 Ctrl-C）。不给 `--base-url` = 进程内引擎（跑完退进程、显存自动释放，
代价是每次重装载）；给了 = 派给常驻引擎服务（复用会话，`--detach` 后拿 `job` 复查）。
参数面、退出码与信封格式见 [`engine_api.md`](docs/engine_api.md)，运行口径见 [`../RUNTIME.md`](RUNTIME.md)。

```powershell
python -m neolab.core manifest --pretty
python -m neolab.core image --prompt "…" --size 1024x1024 --steps 8 --brief
python -m neolab.core image --prompt "…" --family=<族id> --dry-run    # 只解析+校验，不占显存
# 指定件与档（哪个槽放哪个文件）：--dit/--te/--vae 路径、--quant=nvfp4、--lora 路径[:强度]
# 模型根缺省 = <仓库根>/models（派生、自动建）；换根用 --model-root 或 NEO_MODEL_ROOT。
python -m neolab.core image --family=krea2 --quant=nvfp4 --dit=<模型根>\diffusion_models\Krea2\NVFP4\krea2_turbo_nvfp4.safetensors --lora=<模型根>\loras\krea2\Official\krea2_coolblue.safetensors:0.8 --steps 4
# pi-H3 蒸馏 adapter（pruned 基座 + pi_flow 少步格，只收 2/4 步；配对违规显式拒）：
python -m neolab.core video --model dit=minimax_h3_fl2va_pruned_int8_convrot.safetensors --model adapter=pi_h3_1_5_4step_adapter.safetensors --scheduler pi_flow --steps 4 --prompt "…"
# 常驻服务上跑（会话复用 → 第二发起只走采样/解码段）：serve --port 8765，之后带 --base-url
python -m neolab.core serve --port 8765
python -m neolab.core image --base-url http://127.0.0.1:8765 --prompt "…" --progress --brief
```

性能调优口径：`--progress` 逐段进度走 stderr，`metrics.stage_seconds` / `metrics.spans` 给分段墙钟
（装载 / 条件 / LoRA 注入 / 采样 / 解码），`metrics.lora` 给注入条数与 bake/旁路分布，
`unload` 释放常驻会话；家族词表（`quant_formats` / `attn_modes` / `roles`）看 `manifest`，越表 = 显式拒。

## 事实

- 模型资产全部在模型根（`--model-root` > `NEO_MODEL_ROOT` > 派生缺省 `<仓库根>/models`，自动建；
  不特判盘符），本项目只存路径索引，不复制大文件。
- 参照实现：`CodeVideoModel` 项目（本机另一个项目、不在本仓库）的 `cvm/video.py`（公开 diffusers modular 装配 H3 的可运行范本，官方 HF 权重路线）。
- 运行解释器见 [`../RUNTIME.md`](RUNTIME.md)。

## 许可

Apache-2.0。依赖只有 torch / diffusers / transformers / accelerate / safetensors / av / einops / comfy_kitchen（Apache/BSD/MIT）。不 import、不复制 Unsloth Studio 的 AGPL 源码——项目自有 `.venv`（`scripts/setup_venv.ps1` 建）作唯一运行环境，不依赖别的应用。模型文件按 MiniMax 社区许可本地运行。