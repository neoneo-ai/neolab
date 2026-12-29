---
name: neolab
description: 驱动 neolab 自研引擎（neolab CLI / python -m neolab.core / 常驻 HTTP 服务）出图出片、查询（health/manifest/models）、模型取件（download）、预装载（preload）与 GPU 显存窗口纪律。检查引擎就绪、选家族/量化/注意力档、拼生成命令、驱动常驻服务、或跑 GPU 任务前腾显存时使用。
---

# neolab — 自研引擎 agent cookbook

任务式入口。**契约权威是 `docs/engine_api.md`**：本文件与 engine_api / `manifest` 实际输出冲突时，
以 engine_api 与 manifest 为准。

## 0. 前提

- **解释器**（`RUNTIME.md` 口径）：仓库根 `.venv`（`scripts/setup_venv.ps1` 创建：py3.13 + torch CUDA 通道 +
  diffusers 0.42.1 + neolab editable）—— 出图/出片/serve/查询/干跑全用 `.venv\Scripts\python.exe -m neolab.core …`
  （或激活后 `python -m neolab.core …`）；客户端模式本机不需要 GPU。
- **安装**：`python -m pip install -e .[gpu,test]`（pyproject 新加 console script 后要重装一次才出 exe）。
- **三种入口形态**（同一份 `cli.main`）：`neolab …` / `python -m neolab.core …` /
  `python src\neolab\core\cli.py …`。服务另有 `neolab-server`；终端向导 `neolab-wizard`
  （健康→缺口→取件→探针→放行）。
- **环境变量**（import 期读一次，改根要重启进程）：`NEO_MODEL_ROOT`（模型根；CLI 显式参数
  `--model-root` 优先于它；缺省 = 派生 `<仓库根>/models`，自动建，不特判盘符）、
  `NEO_OUT_ROOT`（产物根，默认 `reports/engine`）、`NEO_ENGINE_CACHE`（家族签名缓存）。
- **家族**：`minimax_h3`（视频+音轨双流 / 首尾帧锚点 / 全参考）、`krea2`、`qwen21`、`z_image`（完成）；
  `moss`（preview，参图条件面未通，别在它上面耗）；`flux2` 只有零件、无家族声明。
  `--family` 不给 = `auto`（权重 header 反解）。
- **模型资产全在模型根，仓库只存路径索引——不复制大文件。**

## 1. 三条铁律与退出码

1. **stdout 恒为一份 JSON**（`--pretty` 缩进 2）；进度行与诊断走 **stderr**（`--progress`）；
   栈只在 `--traceback` 时进 `details.traceback`。
2. **校验在入队前完成**（家族/能力位/路径/参数范围）；失败 = 显式 `EngineError`，不进队列。
3. **GPU 作业串行、取消在步间生效、不静默降级**（能力位不足 / 家族认不出 / 出图 nan/inf/平坦 = 显式失败）。

| 退出码 | 含义 |
|---|---|
| 0 | 成功（含 `--detach` 入队成功） |
| 2 | 入队前被拒：家族/能力位/码制/路径/参数越界/参数自相矛盾（argparse 自身也是 2） |
| 3 | 作业终态 failed / cancelled（`code` 取快照的） |
| 4 | `--timeout` 到点：**已对作业发取消** |
| 5 | 传输层：`engine_unreachable` / 响应体违约 |
| 130 | Ctrl-C：**已发取消** |
| 1 | 未预期异常（`code=internal`） |

## 2. 任务一：一次性出图（本地进程，退出显存自动释放）

```powershell
# 最小发：家族 auto、出厂量化档
neolab image --prompt "a red apple on a table" --size 1024x1024 --steps 8

# 指定件与档（哪个槽放哪个文件；模型根缺省 = <仓库根>/models，换根 --model-root / NEO_MODEL_ROOT）
neolab image --family=krea2 --quant=nvfp4 `
  --dit=<模型根>\diffusion_models\Krea2\NVFP4\krea2_turbo_nvfp4.safetensors `
  --lora=<模型根>\loras\krea2\Official\krea2_coolblue.safetensors:0.8 --steps 4

# 只解析+校验，不占显存（参数面拿不准时先跑这个）
neolab image --family=<族id> --prompt "…" --dry-run
```

- `--dit/--te/--vae` 是公共角色简写（等价 `--model 角色=路径`，两处同写简写位赢）；家族专有角色
  （`video_vae` `audio_vae` `tae` `upscaler` `first_frame_vae`）一律 `--model`；合法角色看该家族
  `manifest` 的 `roles`，越表 = `model_role_unknown`。
- `--quant` 不给 = 问家族要出厂档（读本地模型根的盘）；越词表 = `quant_unsupported`；
  `nvfp4` 要 Blackwell（sm_100+），非 Blackwell 请求 = 显式拒（**不静默反量化**）。
- `--lora 路径[:强度]` 可重复；强度按**最后一个**冒号切（Windows 盘符不碎）；`strength=0` = 跳过。
  量化权重走前向旁路、bf16 基座走 bake（采样后逐位还原，下一发 `lora=[]` 不会继承）。
- 参考图 `--ref` 可重复（要家族 `edit_multi_ref=True`）；扩图备图 = 先用 `core/image_prep.py`
  （`pad_for_outpaint` / `scale_to_total_pixels`）产出画布，当第 1 张参考图传。
- 产物落 `out_root`（`health` 里查）；每发出图/出片（request 内嵌在产物元数据里）+ timings 账。

## 3. 任务二：一次性出片

```powershell
neolab video --prompt "…" --frames 39 --first-frame E:\refs\a.png
neolab video --family=minimax_h3 --prompt "…" --frames 73 --tae --upscale 2
```

- 出片专有 flag：`--frames` `--fps` `--tae` `--upscale` `--no-audio` `--first-frame` `--last-frame`
  `--keyframe-noise` `--ref-image/--ref-video/--ref-audio`（各自可重复）。
- `minimax_h3` 走 `17n+5` 帧网格（5/22/39/56/73/90/124/141…）；出厂 20 步（8 步须 turbo 权重或 LoRA；krea2 = 8 / qwen21 = 25）。
- **出片侧有 `--attn`**（`flex` 缺省；`flex_fused`/`sage`/`sol` 显式选，见 manifest），没有 `--residency`。

## 4. 任务三：查询与能力面

```powershell
neolab health                                  # {ok, device, cuda, vram_free_mib, session, families, out_root}
neolab manifest --family=minimax_h3 --pretty  # 能力矩阵：roles / quant_formats / attn_modes / sampling / 能力位
neolab models --role=dit --limit=5            # 模型索引（LoRA/TE/VAE 条目带 engine_family）
neolab models --gaps                          # 仅本地：按家族汇总缺口（缺几项 / 缺多少 GB）
```

- **出片/出图前先查 `manifest`**：能力位（`lora` / `edit_multi_ref` / `negative_cfg`…）、词表
  （`quant_formats` / `attn_modes`）、出厂步数都在里面——越表 = 引擎显式拒，别猜参数。

## 5. 任务四：常驻服务（多发 / 会话复用 / 预热）

```powershell
# 终端 A：起服务（GPU 解释器）
neolab serve --host 127.0.0.1 --port 8765
# 终端 B：客户端（本机可无 GPU）
neolab image --base-url http://127.0.0.1:8765 --prompt "…" --detach
neolab job <job_id>
neolab jobs
neolab cancel <job_id>
neolab unload                                  # 释放引擎常驻权重
neolab preload minimax_h3 --base-url http://127.0.0.1:8765   # 预热常驻会话（首发达不付冷装载）
```

- **两条腿怎么选**：一次性出完收工 = 不给 `--base-url`（进程内引擎，退出显存自动释放，代价 = 每次重装载）；
  接常驻服务 = 给 `--base-url`（复用会话与缓存，`--detach` 后拿 `job` 复查）。
- 会话键 = `(家族, device, dtype, 权重路径集, quant, attn, LoRA 指纹)`；键变 = 整会话卸载重装，不做部分失效。
- `jobs/job/cancel/unload` 必须 `--base-url`（作业表活在常驻服务进程里）。
- 显存预算是**预估提醒、永不是门槛**（`budget_advisory`）；真不够 = 运行期 `vram_oom`
  （结构化诊断 + 完整卸载，不重试）。
- 客户端模式拿到的产物路径是**服务端那台的**；产物根 = `health` 的 `out_root`。

## 6. 任务五：模型取件（只由显式命令触发）

```powershell
neolab download minimax_h3                    # 该族全部必填条目
neolab download z_image --role=dit --dry-run
neolab download krea2 --all --source modelscope
```

- 出图/出片**永不自动取件**：缺件 = `model_not_found` / `model_required`，`details.catalog` 带取件指引。
- 断点续传（`.part` + meta、ETag 对账）；带 sha256 的完成即校验（不吻合 = 改名 `.bad` 保留现场）；
  下载前磁盘对账（留 512 MB）；换源是显式决定（`--source` / `NEO_HF_ENDPOINT`），直连失败 = 退出码 5 + 镜像提示。
- token：`--token`（不回显）或 `HF_TOKEN` / `MODELSCOPE_TOKEN`；`NEO_NO_ACQUIRE=1` = 取件总开关关。
- 清单唯一真源 = `src/neolab/core/catalog/models.json`（双源：ModelScope + HuggingFace）。

## 7. 任务六：GPU 显存窗口（GPU 任务先开窗，跑完必恢复）

24G 卡与常驻大模型（Strata `:8080` / unsloth）抢显存时：

```powershell
python scripts/harness/gpu_window.py --reserve-mib=20000 -- python scripts/harness/m6_engine_smoke.py --family=krea2
python scripts/harness/gpu_window.py --perf -- <cmd>     # 性能测量必须 --perf（强制全卸载，防弹性残留污染账）
python scripts/harness/gpu_window.py --dry-run -- <cmd>
```

- **两个卸载口别混**：引擎常驻权重 = `:8765 /engine/session/unload`（CLI `unload`）；
  Strata LLM 整块 = `:8080 /unload`（另一套契约：Bearer key、不带 Origin 头）。
- 门禁只认 `torch.cuda.mem_get_info`（**nvidia-smi 在 Windows 虚高**，只作报告附注）。
- 恢复在 `finally`（任务失败也载回）；全程落账 `reports/gpu_window.json`。

## 8. 参数面速查

| 组 | flag |
|---|---|
| 生成通用 | `--prompt` `--negative` `--family` `--size WxH` `--seed` `--steps` `--cfg` `--sampler` `--scheduler` `--shift` `--model 角色=名`（可重复） `--lora 路径[:强度]`（可重复） `--out-prefix` `--quant` `--check-determinism` |
| 出图侧 | `--ref`（可重复） `--ref-method` `--ref-resolution` `--attn` `--residency` `--dit-residency` |
| 出片侧 | `--frames` `--fps` `--tae` `--upscale` `--no-audio` `--first-frame` `--last-frame` `--keyframe-noise` `--ref-image/--ref-video/--ref-audio`（可重复） |
| 运行控制 | `--timeout`（秒，0=不限，吃整发墙钟含排队与装载） `--poll` `--progress` `--detach`（需 `--base-url`） `--dry-run` `--brief` `--pretty` `--traceback` |
| 本地 only | `--device auto/cuda/cpu` `--out <产物根>` |
| 客户端 only | `--base-url` `--header K=V`（可重复） `--http-timeout` |
| 请求体打底腿 | `--from <产物>`（内嵌出处，与另两条互斥） / `--request body.json`（`-` = stdin） / `--request-json '{…}'`；逐字段 flag 覆盖打底腿；未知字段 = `request_field_unknown`（不静默丢） |

- `--brief` 只剔调试证据（逐 token 轨迹 / sigma 表 / 逐段计时账 / LoRA 注入明细表），显式打
  `metrics_brief: true` + `metrics_dropped`；**默认不瘦**。
- 复跑/导出出处：`neolab image --from <png/mp4>`（产物内嵌 request 打底，flag 改一位再来）；
  `neolab provenance <产物> [--save r.json]`（检视/导出，落的文件可直接 `--request` 回放）。
  产物旁的 sidecar `.json` 已退役 —— request 内嵌在产物元数据里，metrics 走响应/`timings.jsonl`。
- 性能账：`metrics.stage_seconds` / `metrics.spans`（逐段墙钟，"装载吃了多少秒"不靠推断）、
  `metrics.load_counts`（每角色累计装载次数——连发第 2 发起应为 0 增量）、`metrics.mean_step_seconds`、
  `metrics.peak_bytes`、`metrics.lora`（targets/baked/bypass/unmapped）；每发追加 `<out_root>/timings.jsonl`。

## 9. 常见拒绝码

| code | 含义 |
|---|---|
| `quant_file_mismatch` | `--quant` 与权重 header 码制形态不吻合（details 带 `header_form`） |
| `quant_unsupported` / `attn_unsupported` | 越家族词表（nvfp4 要 Blackwell sm_100+） |
| `model_role_unknown` | 角色不在该家族 `manifest.roles` |
| `request_field_unknown` | 请求体有未知字段 |
| `capability_unsupported` | 能力位关着（如 `lora=False` 的家族收 LoRA） |
| `model_not_found` / `model_required` | 缺件（`details.catalog` 带取件指引） |
| `lora_family_unsupported` / `lora_family_ambiguous` | LoRA header 键零命中 / 多命中（判族只认 header 键，文件名是 hint 不是事实） |
| `component_family_mismatch` | TE/VAE 解剖不是本族的（解析期早失败） |
| `size_not_aligned` | width/height 不满足家族 latent 对齐 |
| `residency_unsupported` | 驻留档越表（合法：`""`/`off`/`cpu`/`vram`，落档看 `metrics.te_residency`） |
| `vram_oom` | 运行期 OOM（结构化诊断 + 完整卸载，不重试） |
| `engine_unreachable` | 客户端连不上服务（退出码 5） |

## 10. 验证与测试（别随手碰 GPU）

| 层 | 命令 | 吃显存 |
|---|---|---|
| A | `python -m pytest tests -q`（fast lane，默认 `-m "not gpu"`） | 否 |
| B | `python scripts/harness/import_smoke.py` | 否 |
| C | `python tools/gpu_gate.py` 放行后，`scripts/harness/gpu_window.py` 包 `m6_engine_smoke.py` + `m6_bench.py` | 是（~20 GB） |

- 测试 lane：`scripts/test.ps1 -Lane fast/heavy/gpu/all`（heavy 要内存余量 ≥20 GB、gpu 要显存余量
  ≥12 GB，不满足 = skip 明账不是失败）；强制开门 = `NEO_GPU_WINDOW=1` / `NEO_RUN_HEAVY=1`。
- 启动 import 预算回归 = `tests/test_startup_import_budget.py`；复测账本 =
  `python scripts\harness\startup_account.py --probe import|build`（两条探针分进程跑）。

## 11. 权威指针

- 契约：`docs/engine_api.md`（路由 / 参数面 / 退出码 / 家族识别 / LoRA / 会话复用 / 预装载 / 显存窗口）
- 架构（R1–R5 依赖方向）：`docs/architecture.md`，`tests/test_architecture.py` 执法
- 运行口径：`RUNTIME.md`；验收证据：`reports/index.md`（按模块归档）
- 家族中立纪律：**engine 核心不写家族名与角色词表**（R1）；词表住家族声明、经 `manifest` 透出