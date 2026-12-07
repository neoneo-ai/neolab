# M21 · Z-Image：引擎路径 vs ComfyUI 路径（基线口径与归属）

日期：2026-12-03。家族：`z_image`（Turbo，CFG=1.0 / 9 步 / shift=3.0 / euler / simple）。
卡：RTX 5090D 24G（`torch 2.13.0.dev+cu132`）。测量纪律：`scripts/harness/gpu_window.py --perf`
开窗（强制卸 LLM，干净卡），性能数字不在共享卡上取。

## 0. 红线与口径（先写这个，再谈数字）

1. **先量再改**：本轮把"逐阶段墙钟"做进引擎（会话快照时间戳差分），从此 13 s 里每一秒都落在
   阶段名上，不再靠 sidecar 之外的推断。
2. **基线的出厂优化态必须先写清**（下表）。不写清就会把"政策差"读成"算子差"——
   DiT 数学与采样链的逐位 parity 早已定档（`docs/z_image.md` §5b/§5c、
   `reports/zimage_dit_profile_*.json`：9 步采样 3.7 s，占整发 31%~43%）。
3. **政策改动不得动数值**：首步自检出厂关、驻留档、清池时机——三条都不进数值路径；
   轨迹与产物逐位不变的执法在测试里（`tests/test_sampler_stats.py`、
   `tests/test_engine_residency.py`、`tests/test_engine_pipeline.py`）。
4. `first_step_bitwise` 的语义不变：它是"自检开时"的首步双前向逐位判据。出厂关之后它是 `None`，
   产物级自证改吃 **同 seed 连发 PNG sha256 逐位同**（脚本记哈希）。

## 1. 基线态清单（ComfyUI 侧开了什么，取证方式写死）

**基线是本机日常运行的那一份**（用户用绘世启动器起在 `127.0.0.1:8188`，本轮全部基线数字都出自它）：
`argv = ["F:\\comfy\\Comfyui-WF-2026.8.8\\ComfyUI\\main.py","--port","8188","--listen","0.0.0.0"]`
—— 逐字取自服务自报的 `/system_stats.system.argv`，**没有 comfy-compiler / fast-disk / mmap 类开关**。
设备行：`cuda:0 NVIDIA GeForce RTX 5090 D v2 : cudaMallocAsync`，`vram_total 25.6 GB`；
`comfyui_version 0.44.0`、frontend `1.57.6`、python `3.12.10`、pytorch `2.10.0+cu130`
（引擎侧 `torch 2.13.0+cu132`，**两侧 torch 不同版**）。

> 上版那条"`--windows-standalone-build --port 8189 --disable-auto-launch`"是我自己 headless 起的
> 对照服务，最后没用它出数（那份没吃到模型库映射）；8189 的 argv 只作"这个安装的最小启动参数"
> 证据保留，**基线读 8188**。

| 项 | 本机状态 | 取证 |
| --- | --- | --- |
| 启动参数 | `main.py --port 8188 --listen 0.0.0.0` | `/system_stats.system.argv`（服务自报，逐字） |
| 权重装载 mmap / fast-disk | 启动参数里**无**（未开） | 同上 |
| comfy-compiler（torch.compile 路） | 启动参数里**无**（未开） | 同上 |
| CUDA 分配器 | `cudaMallocAsync`（ComfyUI 侧） | `/system_stats.devices[0].name` |
| VAE tiling（`VAEDecodeTiled`） | 基线用 `VAEDecode`（整块） | 工作流写死在脚本里（§5c 同一条） |
| attention 后端 | 未取证（服务不自报） | 不猜；两侧都按默认后端跑 |
| Z-Image 量化形态 | `UNETLoader.weight_dtype=default`（bf16 件 / int8-convrot 件各一腿） | `nodes.py:992` 本机档 = default / fp8_e4m3fn / fp8_e4m3fn_fast / fp8_e5m2 |
| TE 形态 | `text_encoders/qwen_3_4b.safetensors`（bf16 4B，`CLIPLoader.type=lumina2`） | `docs/z_image.md` §5b 口径 B |
| 显存策略（smart memory / 常驻） | 模型常驻显存：int8 件 ≈13.7 GiB、bf16 件 ≈15.5 GiB；连发热轮不再装载 | `/system_stats` 前后两读（§5.2） |
| 模型库 | `extra_model_paths.yaml`（`base_path: F:\`）**已生效**：`UNETLoader.unet_name` 129 项，含 `zimage\z_image_turbo_{bf16,int8_convrot}.safetensors`、`zimage\z_image_turbo_bf16.safetensors` | `/object_info`（就绪判据同此） |

> 上版写"出图腿未跑：模型目录里没有 Z-Image 件 / 映射未生效"——**那是 8189 那份 headless 服务的事实，
> 对 8188 不成立**。8188 的件名清单本轮已逐字取到（129 项），出图腿已跑通（§5.2）。

### 1.1 基线腿是"ComfyUI 现在就这样"，不是"ComfyUI 优化后"

基线必须在**声明过的运行状态**下测：进程启动参数、模型目录所在盘、量化件版本、
attention 后端、`torch.compile` 与否、VAE 是否 tiled、有没有 offload。
**不声明 = 不可比**。M13 那条红线在这里同样成立：`torch.compile` 在本机 bf16 上是
**10.342 s/step vs 基线 0.715 s/step**，谁的运行状态里藏着这种开关，谁的数字就作废。
ComfyUI 侧 flags 的唯一出处是 `/system_stats.system.argv`（上面已取，逐字）。

### 1.2 同卡窗、同件、同 seed、同 sigma

- 同卡窗：两侧都要在**没有第三方占卡**的状态下跑（本轮最终用的是 clean 态：Strata 关闭、
  ComfyUI 空闲、起始 used 2484 MiB）；开窗（`gpu_window --perf`）只在第三方占卡时才用，
  且要记录窗口开卡读数（首版引擎腿 `torch_free=22839 MiB`，clean 轮次不开窗）；
- 同件：同一份权重文件（同一 SHA256）—— 引擎侧走注册表（本轮 `zimage/z_image_turbo_int8_convrot.safetensors`），
  ComfyUI 侧走节点输入，件名写进报告；
- 同 seed / 同 sigma 表：两侧同 seed、同 sampler/sigma（`riscv` 的 sigma 表与引擎侧逐位一致，
  见 `neolab/sampling/riscv.py:RISCV_SIGMAS_9/10/16/25`）；
- 同尺寸：`832x1216` 与 `1024x1408` 两档，各自成表。

### 1.3 本机测量环境的硬事实（决定哪些数字能读；本轮已修正上版一条错判）

上版写的是"`/unload` 之后 `strata` 仍占 WS 54.14 GB" —— **错**。本轮用
`reports/perf/_unload_ram_probe.py`（卸载 → 每 10 s 采一次，连采 240 s）测清楚了：

| 时刻 | 可用物理 | `strata` WS | 显存 used | 读数含义 |
| --- | --- | --- | --- | --- |
| 卸载前 | 5.85 GB | 69.85 GB（pid 11888） | 18559 MiB | 满载常驻 |
| +7.2 s（`/unload` 返回） | **78.01 GB** | 0.89 GB（**pid 36012**，子进程重启） | 3144 MiB | **host 内存已全还** |
| +18.9 s | 73.99 GB | 5.88 GB | 6519 MiB | 自己开始重载 |
| +49.6 s | 48.85 GB | 30.93 GB | 8796 MiB | 重载中 |
| +59.8 s | **6.43 GB** | 72.79 GB | 9082 MiB | **已吃满** |
| +70 s 起 | 5.0-5.2 GB | 73.78 GB | 18.9 GB | 稳定回到满载 |

结论（三条，全部实测）：

- `/unload` **会**还 host 内存，而且是秒级（7.2 s）——上版那个 54 GB 是**自动重载之后**采的；
- 卸载后约 10 s 起 Strata 会**自己重新加载**（用户确认：是"又有交互"触发，不交互不会回来），
  50 s 内把 72.79 GB WS + 19 GB 显存吃回去 —— 这就是第一版窗口跑到一半基线卡死 3 分钟、
  零磁盘读的真因；
- 所以窗口纪律要么 `--hold-down`（见它回卡就再卸），要么干脆让用户**把 Strata 关掉**。
  本轮 §5.2/§5.2b 的全部数字都是后者：clean 态（无 `strata` 进程、GPU 起始 2484 MiB、
  可用物理 72.1 GB），**bf16 也因此变得可读**（`denoiser_load` 8.8-12.4 s，不再有 829 s 那种畸形值）。

仍然保留的读法纪律：`1024x1408` 的 bf16 档在 24 GB 卡上贴近分配器边缘（峰值 19771 MiB），
该档数字只作存在性证据；可当基线读的是 **832x1216**（int8 与 bf16 都可）。

## 2. 引擎侧已量到的事实（M-Z2 那批，开窗实测）

`docs/z_image.md` §5d 的 13.1 s / 13.7 s 口径（832x1216 / 9 步 / seed 42 / CFG=1.0）：

| 项 | int8 档 | bf16 档 |
| --- | --- | --- |
| 整发墙钟（首轮） | 13.1 s | 13.7 s |
| DiT 采样 | 3.7 s | 5.6 s |
| 非采样部分（装载 + 条件 + 解码 + 池） | 9.4 s | 8.1 s |
| 峰值显存 | 13.97 GiB | 19.77 GiB |

同节取证到的政策事实：TE **每发从磁盘重读**（int8 4.2 GiB / bf16 7.5 GiB，实测 6-8 s 量级）、
`empty_cache()` 每发重建 CUDA 段（采样期 `reserved` 涨到 2x、`free` 归 0）、
默认首步双前向（首步 2x 计算）。

## 3. 本轮落地的政策改动（三条，全部有账可查）

| # | 改动 | 出厂态 | 证据键（sidecar） | 数值影响 |
| --- | --- | --- | --- | --- |
| 1 | 首步双前向自检出厂关 | `check_determinism=False` | `first_step_bitwise=null` | 无（关掉只是不再自检） |
| 2 | 条件塔驻留（家族 `te_residency="cpu"`，请求位 `residency`） | CPU 常驻 + pinned 升回 | `te_residency` / `load_counts` / `promote_counts` | 无（装载位置，不改算子） |
| 3 | 清池时机：一发内不清，收尾 `settle()` 统一清 | 段复用 | `session.stages[].reserved` | 无 |
| 4 | 逐阶段墙钟 | `stage_seconds` | `metrics.stage_seconds`（含采样期 `stepN` 刻度） | 无（只加计时） |
| 5 | 轨迹标量改设备侧累积、收尾一次搬回 | 默认 | `metrics.trajectory` 逐位不变 | 无（同一条 fp32 归约 + 同一条换算） |

降级口径（绝不假装省了）：`vram` 付不起 → `cpu`；量化件落不了 CPU → `off`（= 旧行为）。
落档写进 `te_residency`，声明与兑现分开记。

## 4. 测量工具链（本轮建 + 本轮踩到的口径）

```bash
# 引擎侧：逐阶段墙钟 + 装载/驻留账 + 产物哈希
# 关键口径：驻留 A/B 必须 `--no-unload-between`（会话不卸），否则每轮都是冷会话，驻留没有兑现面
python scripts/harness/gpu_window.py --perf -- python scripts/perf/zimage_stage_bench.py \
  --quant=int8 --denoiser=zimage/z_image_turbo_int8_convrot.safetensors \
  --residency=off,cpu --determinism=off --sizes=832x1216 --steps=9 --rounds=4 --no-unload-between
# 落 `reports/perf/zimage_stage_bench_<stamp>.json`
# 注：int8 件在 `diffusion_models/zimage/` 子目录里，裸名会被码制执法挡下（`quant_file_mismatch`）
#     —— `--denoiser/--clip/--vae` 就是为此加的；一腿被挡下不拖垮矩阵（挡下的事实进报告）

# ComfyUI 侧基线：/prompt -> /history 的服务端时间戳 + system_stats 峰值 + /view 产物哈希
python scripts/perf/comfyui_baseline.py --rounds=3 --sizes=832x1216 --dtype=default
# 落 `reports/perf/comfyui_baseline_<stamp>.json`

# clean 态（本轮最终采用）：Strata 整个关掉，连窗口都不开 —— 引擎腿与基线腿直接背靠背跑
python scripts/perf/zimage_stage_bench.py --quant=int8 \
  --denoiser=zimage/z_image_turbo_int8_convrot.safetensors --residency=off,cpu \
  --determinism=both --sizes=832x1216 --steps=9 --rounds=3 --no-unload-between \
  --out=reports/perf --label=clean2
python scripts/perf/zimage_stage_bench.py --quant=bf16 \
  --denoiser=zimage/z_image_turbo_bf16.safetensors --residency=cpu \
  --determinism=off --sizes=832x1216 --rounds=3 --no-unload-between --label=engine_bf16
python scripts/perf/comfyui_baseline.py --base=http://127.0.0.1:8188 --rounds=3 --sizes=832x1216 \
  --unet='zimage\z_image_turbo_int8_convrot.safetensors' --clip=qwen_3_4b.safetensors \
  --vae=ae.safetensors --dtype=default --free=first --label=comfy_int8
```

三条 clean 态的口径（比开窗更容易做错）：

1. **就绪判据用 `/object_info`**：`UNETLoader.unet_name` 里要有 `zimage\…`（`n=129`），
   不要用 `/view` 探目录（无件名时它一律 404，探不出"映射吃没吃到"）；
2. 引擎腿与基线腿**不能同时跑**（同卡抢显存/带宽），必须背靠背；
3. 基线腿的冷口径要显式 `--free=first`，否则第一发就吃到上一次的缓存（本轮 int8 热 1.63 s /
   冷 4.22 s 差在装载，不标明就会被读成"ComfyUI 出图只要 1.6 s"）。

对照纪律（`scripts/harness/gpu_window.py` 头部那条坑）：默认每腿之间 `api.unload()` 归零会话，
跨腿只比**阶段墙钟**，不比绝对步时（同进程先后腿的步时本机实测方向都是反的）。
本轮再加两条：
1. 测驻留用 `--no-unload-between`，测冷启动用默认（两者不可混在一张表里）；
2. 连跑多窗时**不要**让恢复落在别人的测量中间（`--keep-down` 的窗口要在矩阵外单独收尾），
   否则 Strata 的 `/load` 填缓存会抢显存与 RAM —— 本机实测过这种污染。

## 5. 测量表（2026-12-03 实测填充）

出处（全部落盘，`reports/perf/` 下可直接复核）：
`zimage_stage_bench_20261203-185341.json`（**clean 态主表**：off/cpu × det off/on × 3 轮，§5.1/§5.2c）、
`zimage_stage_bench_20261203-190550.json`（clean 态 bf16 腿）、
`zimage_stage_bench_20261203-162332.json`（首版驻留 A/B，warm 会话）、
`zimage_stage_bench_20261203-162530.json`（首版自检 A/B）、
`zimage_stage_bench_20261203-155448.json`（首版冷会话腿：每轮之间 `api.unload()`）、
`comfyui_baseline_20261203-190028.json`（ComfyUI int8 件热腿）、
`comfyui_baseline_20261203-190404.json`（ComfyUI bf16 件：`/free` 冷腿 + 2 热腿）、
`zimage_stage_bench_20261203-192027.json`（**批次 3 A/B**：int8 × denoiser_residency off/cpu/vram）、
`zimage_stage_bench_20261203-192307.json`（批次 3 bf16 A/B）、
`zimage_stage_bench_20261203-192941.json` / `-193013.json`（**批次 3 出厂默认腿**：int8 / bf16）、
`_unload_ram.log`（Strata 卸载→自动重载的 RAM 曲线，§1.3）。
首版那三份是在 `gpu_window --perf` 窗口里跑的（`torch_free=22839 MiB`），本轮 clean 三份没开窗
（Strata 已退出，GPU 起始 2484 MiB）——两批不可混读，表中已分列。

### 5.1 驻留 A/B：int8 / 832x1216 / 9 步 / 会话不卸（`--no-unload-between`）

件：`zimage/z_image_turbo_int8_convrot.safetensors`；`check_determinism=False`；seed 42-45。
整发墙钟由脚本自己掐表（`wall_seconds`），阶段账见 `stage_seconds` 的口径说明（§5.4）。

| 轮 | residency | 整发墙钟 | `load_counts.te` | `promote_counts.te` | `te_residency` | `te_pinned` | peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1（冷） | off | 23.478 s | 1 | – | off | False | 13806 |
| 2 | off | 15.890 s | 2 | – | off | False | 13969 |
| 3 | off | 13.902 s | 3 | – | off | False | 13969 |
| 4 | off | 14.043 s | 4 | – | off | False | 13969 |
| 1（冷） | cpu | 16.764 s | 1 | – | cpu | True | 13806 |
| 2 | cpu | 9.788 s | **1** | **1** | cpu | True | 13969 |
| 3 | cpu | 9.798 s | **1** | **2** | cpu | True | 13969 |
| 4 | cpu | 9.723 s | **1** | **3** | cpu | True | 13969 |

**判据逐条兑现**：`residency=cpu` 的第 2 轮起 `load_counts.te` 不涨（1→1→1）、
`promote_counts.te` 逐发 +1、`te_residency=cpu` / `te_pinned=True` 落档。
热轮均值 **14.61 s → 9.77 s（-4.84 s，-33%）**；峰值显存两档**逐轮相同**（13806 / 13969 MiB）
—— CPU 驻留没有把峰值抬起来（设计目标）。
冷轮 23.48 → 16.76 s 只作存在性证据：off 腿先跑，已把件读进页面缓存，顺序效应不洗。

对照的冷会话腿（每轮之间 `api.unload()`，`reports/perf/zimage_stage_bench_20261203-155448.json`）
给了阶段级形状：off 腿首轮 `denoiser_load 7.227 / condition_load 12.848 / condition 1.395 /
step0 0.683 / step5 1.300 / 采样余量 0.768 / decode_load 0.502 / decode 0.365`，
其后各轮 `condition_load` 稳定在 **5.4-5.5 s** —— 这就是「TE 每发从磁盘重读」那一格的原价，
与 §5.1 里 cpu 腿把它压到 0.03-0.06 s 的读法互相咬合。

### 5.2 ComfyUI 对照腿（已跑通，同一 clean 态、同一件、同一 sigma）

服务由用户日常方式起在 **8188**（`/system_stats` 的 argv 逐字入账）：
`F:\comfy\Comfyui-WF-2026.8.8\ComfyUI\main.py --port 8188 --listen 0.0.0.0`，
comfyui 0.44.0 / python 3.12.10 / **torch 2.10.0+cu130** / 分配器 **cudaMallocAsync**，
`--windows-standalone-build` 与 compile / fast-disk / mmap 相关开关**一个都没有**（argv 里没有，不猜）。

就绪判据（用 `/object_info` 判，比 `/view` 稳）：`UNETLoader.unet_name` 长度 129、
其中含 `zimage\z_image_turbo_int8_convrot.safetensors` 与 `zimage\z_image_turbo_bf16.safetensors`
→ 模型库映射吃到了。**顺带纠正上一版的一条错判**：0.44 的加载器 combo **确实**随 `/object_info`
下发（`n=129` 的字符串表就在眼前），上一版"响应里不含 `.safetensors`"是我探针写错，作废。

工作流按 Z-Image 出厂形态接（`docs/z_image.md` §5c，与引擎腿同参数）：
`UNETLoader → ModelSamplingSD3(shift=3.0) → KSampler(euler, simple, CFG=1.0, 9 步, denoise=1.0)`
+ `CLIPLoader(type=lumina2)` + `CLIPTextEncode`（正/负各一，CFG=1 下负支不参与）
+ `EmptySD3LatentImage`（ZImage 继承 Lumina2 的 SD3 潜空间：16 通道 /8）+ `VAEDecode` + `SaveImage`。
两处踩过的口径：KSampler 必填是 `positive`/`negative`（不是 `conditioning`）；潜空间必须
`EmptySD3LatentImage`（`EmptyLatentImage` 出 4 通道，形状不对）。

冷口径用 `POST /free {"unload_models": true, "free_memory": true}`（200 + 空体，脚本已容错空体）；
`execution_seconds` 读 `status.messages` 里的 `execution_start` / `execution_success` 毫秒戳
（顶层的 `execution_start` 键不存在，早先读它是 `None`）；产物在 `outputs.<node_id>.images` 下
（不是 `outputs.images`）。

| 腿 | 件 | 轮 | 服务端执行秒 | 提交→出队墙钟 | 跑前/跑后 vram_free | 产物 sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| int8 件（cold，先 `/free`） | `zimage\z_image_turbo_int8_convrot` | 1 | **4.223** | 7.20（含 2.25 s 排队，`/free` 卸载在飞） | 6.9 → 8.6 GiB | `7cf5ddfd…` |
| int8 件（热，已缓存） | 同上 | 1-3 | **1.734 / 1.639 / 1.629** | 2.03 / 2.07 / 2.04 | 8.6 → 8.6 GiB | `093e0408…` / `72fdc7b9…` / `5979dd8f…` |
| bf16 件（cold，先 `/free`） | `zimage\z_image_turbo_bf16` | 1 | **6.928** | 7.06 | 22.1 → 6.9 GiB | `33eaf12e…` |
| bf16 件（热） | 同上 | 2-3 | **2.774 / 2.733** | 3.03 / 3.05 | 6.9 → 6.9 GiB | `5ee625d4…` / `bb63266e…` |

两条要写进脚注的读法：

- ComfyUI 的 warm 数字**不含 TE 编码**：正负两条 `CLIPTextEncode` 的输入（同 clip、同 text）
  在连发里命中节点缓存（`status_messages` 里就是 `execution_start, execution_cached,
  execution_success`），被 `execution_cached` 跳过；引擎侧每发都重编码（int8 0.31 s / bf16 0.70 s）。
- ComfyUI 的 warm 数字**含** 9 步 KSampler + VAEDecode（seed 变 → 两个节点必重算）。

### 5.2b 跨侧对照（clean 态：Strata 已退出、ComfyUI 空闲、GPU 起始 2484 MiB）

同件 `zimage/z_image_turbo_int8_convrot.safetensors`、同 832x1216、9 步、CFG=1.0、shift=3.0、
euler/simple、seed 42-44、`--no-unload-between` 连发 3 轮（引擎侧 `residency=cpu`）：

| 侧 | 码制 | 冷/热 | 整发墙钟 | 其中"算子段" | 其中"装载段" | peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 引擎 | int8 | 热（2-3 轮） | **10.96 / 11.01 s** | 2.68 s（cond 0.31 + 9 步 2.30 + decode 0.02 + cond_load 0.05） | **6.05 s（denoiser 重读，占 55%）** | 13969 |
| 引擎 | int8 | 冷（1 轮） | 19.33 s | – | – | 13806 |
| 引擎 | bf16 | 热（2-3 轮） | **22.75 / 20.41 s** | 4.20 s（cond 0.70 + 9 步 3.32 + decode 0.16） | **8.81-11.20 s（denoiser 重读，占 43-49%）** | 19771 |
| ComfyUI | int8 件 | 冷（`/free` 后） | 7.20 s（exec 4.22 s，排队 2.25 s） | – | – | ≈13.7 GiB |
| ComfyUI | int8 件 | 热 | 2.03-2.07 s（exec **1.63-1.73 s**） | 1.63-1.73 s（含 VAE decode，不含 TE 编码） | 0（模型常驻显存，13.7 GiB） | ≈14000（22.3-8.6 GiB 反推） |
| ComfyUI | bf16 件 | 冷（`/free` 后） | 7.06 s（exec 6.93 s） | – | – | ≈15500（22.1-6.9 GiB 反推） |
| ComfyUI | bf16 件 | 热 | 3.03-3.05 s（exec **2.73-2.77 s**） | 2.73-2.77 s | 0 | 同上 |

**读法（这是本轮最关键的一格）**：把"装载段"从两边都剥掉，算子段的差距只有
**1.6×（int8：2.30 s vs ≈1.6 s）/ 1.2-1.3×（bf16：3.32 s vs ≈2.6 s）**；
一旦把引擎"每发重读 denoiser"算进来，端到端差距变成 **5.4×（11.0 vs 2.04 s）**。
也就是说：**当前跨侧差距的主体是政策（去噪器不驻留），不是算子**——
这正好把批次 3（去噪器驻留 + pinned staging 复用）顶到第一优先。

### 5.2c 首步双前向自检的墙钟 A/B（这一格终于可读了）

同一 leg 内连发、同件 int8、`residency=cpu`：

| `check_determinism` | 热轮墙钟 | `step0` | `mean_step_seconds` | `first_step_bitwise` |
| --- | --- | --- | --- | --- |
| False | 10.96 / 11.01 s | 1.83 / 1.86 s | 0.258 / 0.254 | None（出厂不跑） |
| True | 10.76 / 10.79 s | 2.10 / 2.10 s | 0.276 / 0.282 | True |

自检的代价落在首步：`step0 +0.27 s`、`mean_step +0.02 s/步`；整发墙钟差异被
`denoiser_load` 的轮间抖动（5.64-6.11 s）盖住，**净代价 ≈ 0.3 s/发（约 3%）**。
所以"出厂关掉它"省的不是大钱（真正的大钱是装载），但它确实是白送的 3%，
且 `first_step_bitwise=True` 只在显式要证时才付这笔钱。


### 5.3 产物级自证（红线：政策改动不动数值）

同 seed 的 PNG sha256，跨 **residency=off / cpu**、跨 **check_determinism=False / True**、
跨 **开窗态 / clean 态**、跨 contaminated 轮次全部逐位相同（统计口径：扫
`reports/perf/zimage_stage_bench_*.json` 全部腿，按哈希归并）：

| seed | 码制 | PNG sha256 | 命中腿数（跨 6 个数据件） |
| --- | --- | --- | --- |
| 42 | int8 | `c8aead6eaa6a74bbf105f0226fb633d828c2bdca459960ca5b2e13cfa01b5401` | **6**（off/cpu × det off/on × 冷/warm × 开窗/clean） |
| 43 | int8 | `90ce937c44b0b8e216e8abd33b76aae75fc416007a522110b207bb020d0a5d32` | **6** |
| 44 | int8 | `075b37821f8baeecf07c93c5c78c7ccff49d241660a63ec564cb1e489fa11140` | **6** |
| 45 | int8 | `e37e573a33bc28e13eaaa3fd91cdb3ea113ad91884035603587b21ebe45221e7` | 3 |
| 42/43/44 | bf16 | `034c608c…` / `70358e57…` / `addbff19…` | 各 1（bf16 三个 seed 各一发，与 int8 不同码制、不同哈希，符合预期） |

`check_determinism=True` 的腿里 `first_step_bitwise=True`（首步双前向逐位自证通过），
且与 `False` 腿同 seed 同哈希 → **自检开关出厂关不影响产物**，驻留档同理。
seed 43 那一发跑了 265 s（RAM 饥饿污染）但哈希与 15.89 s 那发逐位同 —— 污染只影响墙钟，不影响数值。
**同一串 int8 哈希在 6 次独立进程运行里复现**（含两次显存窗口态、一次 RAM 饥饿态、一次 clean 态），
这是"政策改动没动数值"最硬的一份证据。

### 5.4 本轮从测量工具里抓出来的假账（已修 / 已立靶）

1. **warm 会话里 `stage_seconds` 跨发累加**：常驻会话连发时阶段名重复，差分把前一发的耗时并进
   后一发（实测 `denoiser_load` 累到 300 s 的假账）。已修：`EngineSession.start_job()` 在每发起点
   归零阶段时间轴，**装载/升回/驻留三本账不归零**（跨发复用是政策兑现的证据）。
   执法：`tests/test_engine_residency.py::test_start_job_zeroes_the_stage_clock_and_keeps_the_ledgers`。
2. **"Strata 卸载后仍占 host 54 GB" 是错读**（本轮用 `reports/perf/_unload_ram_probe.py` 推翻）：
   `POST /unload` 在 **7.2 s** 内就把 host 内存全还了（可用物理 5.85 → **78.01 GB**，
   `strata` WorkingSet 69.85 → 0.89 GB，**引擎子进程 PID 都换了**）。早先那个"仍占 54 GB"的读数
   是**自动重载之后**采的：卸载后约 10 s 起 Strata 自己开始重新加载（用户确认是"又有交互"触发，
   不交互就不会回来），50 s 内吃回 **72.79 GB WorkingSet + 19 GB 显存**——
   这正是第一版窗口跑到一半基线卡死 3 分钟的成因。
   窗口纪律因此加两条：`--hold-down`（窗口期轮询 `/metrics`，见它进 busy 态或显存被吃回就再卸）
   与 `window_dirty` 判据；本轮最终改用**用户把 Strata 整个关掉 + 线上 LLM**的干净环境，
   连窗口都不用开（§5.2b 的 clean 态：GPU 起始 2484 MiB，无 `strata` 进程）。
3. **`window_dirty` 的脏线会误报自家腿**：脏线按 `total - min_free + 2000 MiB`（≈8455 MiB）算，
   而引擎自身 int8 峰值就是 13969 MiB → 只要腿真在跑就必然触发。**这条判据只能用来抓"别人的
   模型搬回卡上"，不能当"本腿超预算"用**；本轮的处置是把两条读数分开看（`hold_down` 的
   `vram_free_mib` 走 Strata 自己的账，`window_watch` 的 used 含本腿）。
4. **去噪器每发重读**（真实开销，不是假账，本轮已量到价）：Z-Image 声明
   `release_role_before_decode="denoiser"`（`families/z_image.py:435`），warm 会话里
   `load_counts.denoiser` = 1→2→3→4 —— 解码前把去噪器卸了，下一发只能从磁盘重读。
   clean 态实测：**int8 6.05 s / bf16 8.81-11.20 s 每发**，占整发的 **55%（int8）/ 43-49%（bf16）**。
   **批次 3 的头号靶子**（驻留去噪器 + 复用 pinned staging buffer）。
5. 附注：pinned 升回目前是**每发重分配** 4.2 GiB（`quant/mount.py`），在 RAM 饥饿窗口里会诱发
   系统性卡顿（265 s 那一发的成因之一）→ 批次 3 要把 pinned 缓冲做成常驻复用。

### 5.5 批次 3：去噪器驻留 + pinned 宿主缓冲复用（§6 头号靶子，已兑现）

政策：`FamilySpec.denoiser_residency`（+ 请求位 `denoiser_residency`，词表与 `te_residency` 同一套）
+ `quant/mount.py` 的**宿主影子表**（pinned CPU 常驻缓冲跨发复用，`release_role` 时才归还）。
出厂档 = `"vram"` 起手 + 自动降级链（`vram → cpu → off`，判据是真实空闲显存）。

出处：`zimage_stage_bench_20261203-192027.json`（int8 三档 A/B）、`-192307.json`（bf16 A/B）、
`-192941.json` / `-193013.json`（**出厂默认**腿：int8 与 bf16 各 3 轮）。

| 码制 | 腿 | 热轮墙钟 | `denoiser_load` | `decode_load` | `loads.denoiser` | `promotes.denoiser` | peak | sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| int8 | 基线 `denoiser_residency=off`（同会话配对） | 8.75 / 8.79 s | 5.12 / 5.14 s | 0.14 s | 1→2→3 | – | 13969 MiB | 不变 |
| int8 | 请求 `cpu` | 5.68 / 5.33 s | 1.23 / 0.96 s | 0.94 / 0.86 s | **1→1→1** | 1→2 | 13986 MiB | 不变 |
| int8 | **出厂（vram）** | **3.42 / 3.49 s** | **0.000 s** | **0.000 s** | **1→1→1** | – | 13981 MiB | 不变 |
| bf16 | 基线（off） | 15.35 / 15.20 s | 8.97 / 8.86 s | 0.13 s | 1→2→3 | – | 19771 MiB | 不变 |
| bf16 | **出厂（vram，真留卡）** | **4.65 / 4.67 s**（清池前 5.69、cpu 档 7.16） | **0.000 s** | 0.17-0.19 s（清池） | **1→1→1** | –（不再搬） | 19779 MiB（+8） | 不变 |

- **int8 −60%（配对）/ −68%（对 §5.2b 的 10.96 s）**：解码期 6.3 GB 付得起 → 去噪器不出卡，
  两个搬运阶段都是 0.000 s。**bf16 −69%**：11.5 GB 也**真留卡**（留卡是零分配动作，
  旧门控把它当"要从 CPU 升回"才判成付不起），代价只剩解码前 0.17 s 清池。
- **pinned 复用是可读的**（`cpu` 档仍在）：bf16 首次落 CPU（页锁定 12.3 GB）`decode_load` =
  4.64-7.53 s，第二轮起原地覆盖 = **0.58 s**（8-13 倍差）。
- **顺手抓到两个真 bug**：① `keep_role` 的降级判据拿 MiB 跟字节比（`room < resident`），
  于是 `vram` 档**从来没生效过**；② 余量门控套在**本来就在卡上**的角色上（应只对"从 CPU 升回"
  生效）+ `cuda` vs `cuda:0` 判据坑。两处都修了，余量账（`residency_room_mib` /
  `residency_need_mib`）进 `session.info`，回归
  `test_vram_residency_keeps_the_role_when_there_is_room` /
  `test_vram_residency_does_not_gate_an_already_resident_role`。
- 峰值 int8 +12 MiB、bf16 +8 MiB；int8 三条与 bf16 三条 sha256 与 §5.3 逐位相同 —— 红线未动。

跨侧刷新（同 §5.2b 口径）：引擎 int8 **3.49 s vs ComfyUI 2.04 s = 1.7×**（原 5.4×）；
bf16 **4.66 s vs 3.03 s = 1.5×**（原 6.7×）。剩下的差距逐项见 §5.6（算子 + 首步固定 + TE 重编码）。


### 5.6 剩余差距逐项归因（回答"1.7× / 1.5× 差在哪"）

测量件：引擎 `b3_gate_int8`（`-195003.json`）/ `b3_trim_bf16`（`-194656.json`），
ComfyUI `comfyui_baseline_20261203-193736.json`（steps=1，热 exec **0.439 s**）+
`:1937xx` steps=9（热 exec **1.657/1.670 s**）→ **斜率 0.1535 s/步，截距 0.285 s**（VAE+SaveImage）。
引擎侧新加三处计时：`metrics.settle_seconds`（清池）、`metrics.png_seconds`（写盘）、
`metrics.post_seconds`（`decode_call` / `image_stats` / `to_uint8`，把"解码真活落在哪个同步点"逼出来）。

**int8：引擎 3.42 s vs ComfyUI 2.03 s（差 1.39 s）**

| 项 | 引擎 | ComfyUI | Δ | 占比 |
| --- | --- | --- | --- | --- |
| 9 步采样（稳态 0.25 vs 0.1535 s/步） | 2.25 s | 1.38 s | **+0.87** | 63% |
| 每发首步固定开销（prepare_latent/首步预热） | +0.44 s | ≈0 | **+0.44** | 32% |
| TE 每发重编码 + pinned 升回 | 0.33 s | 0（`execution_cached` 跳过） | **+0.33** | 24% |
| 清池 `settle()` | 0.18 s | 0（不交还池） | **+0.18** | 13% |
| VAE 解码 + PNG 写盘 | 0.14 + 0.09 s | 0.285 s 内含 | −0.05 | −4% |
| 框架/轮询（`/history`、`/view`、metrics） | 0.15 s | 0.36 s | −0.21 | −15% |

**bf16：引擎 4.66 s vs ComfyUI 3.03 s（差 1.63 s）**

| 项 | 引擎 | ComfyUI | Δ | 占差距 |
| --- | --- | --- | --- | --- |
| 9 步采样（0.369 vs 0.272 s/步） | 3.32 s | 2.45 s | **+0.87** | 53% |
| 每发首步固定开销 | +0.44 s | ≈0 | **+0.44** | 27% |
| TE 每发重编码 + 升回 | 0.33 s | 0（节点缓存） | **+0.33** | 20% |
| 解码前清池（池占比 ≥75% 才清） | 0.17 s | 0 | **+0.17** | 10% |
| 清池 `settle()` | 0.15 s | 0 | **+0.15** | 9% |
| VAE+写盘 / 框架 | 0.23 / 0.13 s | 0.285 / 0.30 s | −0.22 | −14% |
| ~~去噪器驻留往返~~ | **0**（`den=vram` 真留卡） | 0 | 0 | 已消除 |

**这一节挖出来的三件事**（前两件已修，第三件进批次 4）：

1. **bf16 的"5 秒悬崖"是自家缓存池的碎片，不是算子**：`image_stats` 里量到 4.8-5.7 s 的
   同步等待，`reports/perf/_decode_probe.py` 三分口径（raw/sync/free）证明：同一发在解码前
   `empty_cache()` 后 `decode` 只要 **0.139 s**。Windows 无 `expandable_segments`，池在
   19.8/24 GB 峰值下无法满足解码那批新形状 → 走 `cudaFree`+`cudaMalloc` 慢路径。
   已修：`session.trim_pool()` 在解码前按**池占比 ≥75%** 门控清池（int8 不触发，bf16 触发），
   **bf16 7.16 → 5.69 s**，sha256 不变。
2. **"引擎也可以常驻"——旧门控把留卡判成"付不起"**：bf16 11.5 GB 的去噪器本来就在卡上，
   `keep_role(vram)` 却拿"空闲 < 常驻"去门控（那是给"从 CPU 升回"用的判据），于是每发白搬
   1.22 s。修法：`mount.module_on_device()` 先判角色是否整副在卡上，在卡上 = 零分配动作、
   不门控；只有真要搬张量时才谈余量。**bf16 再 5.69 → 4.65 s（对批次 3 前累计 −69%）**，
   `denoiser_residency` 从 `cpu` 变 **`vram`**、`promotes.denoiser` 归零，峰值 +8 MiB，sha 不变。
   （同一次还抓到 `torch.device("cuda") != torch.device("cuda:0")` 这个判据坑。）
3. **每发首步固定 +0.44 s**（int8/bf16 都有）：`step0` 比稳态单步贵 0.44 s，且**每一发都付**
   （不是只在冷会话）。候选：`prepare_latent` 的 randn/搬卡、sigma 表、首步 kernel 选择。
   批次 4 第一刀。


## 6. 差距归属表（本轮全部定档，数字来自 §5.2b）

背景口径：clean 态、832x1216、9 步、CFG=1.0、shift=3.0、euler/simple、同件同 seed。

| 差距来源 | 归属 | 价格（实测） | 状态 |
| --- | --- | --- | --- |
| TE 每发重读磁盘 | 政策 | **−6.25 s/发**（`condition_load` 6.29 → 0.04 s） | **已兑现**：热轮 16.0 → 11.0 s（−31%），峰值显存不变、产物逐位不变（§5.1/§5.3） |
| 去噪器每发重读磁盘 | 政策 | **int8 6.05 s（占 55%）/ bf16 8.81-11.20 s（占 43-49%）** → 落到 0.000 s / 0.43 s | **已兑现（批次 3）**：int8 8.75 → **3.42 s（−61%）**、bf16 15.2 → **7.16 s（−53%）**，`loads.denoiser` 1→2→3 变 **1→1→1**，峰值/产物不变（§5.5） |
| 首步双前向自检 | 政策 | **≈0.3 s/发（3%）**：`step0 +0.27 s`、`mean_step +0.02 s/步` | 出厂已关；产物级与墙钟级 A/B 都已取证（§5.2c/§5.3） |
| 采样算子本体 | 算子 | **int8 1.6×**（2.30 s vs ≈1.6 s）/ **bf16 1.2-1.3×**（3.32 s vs ≈2.6 s），9 步同尺寸 | **已定量**：算子差是次要项（原 5.4× 里只占 1.6×） |
| 端到端总差 | — | **1.7×**（3.49 vs 2.04 s）/ bf16 **1.5×**（4.66 vs 3.03 s）；批次 3 前是 5.4× / 6.7× | 逐项拆解见 §5.6：int8 以算子+首步+TE 重编码为主；bf16 剩余项与 int8 同形（驻留往返已归零） |
| `empty_cache()` 每发重建段 | 政策 | 已改收尾清池，本轮未单独取 `reserved` 曲线 | 挂账 |
| 轨迹标量的逐步 GPU→CPU 同步 | 政策（计时开销） | 已改设备侧累积一次搬回（逐位等价的单测执法） | **已兑现** |
| host RAM 饥饿 | 测量政策 | 上版把 bf16 装载抬到 829 s；clean 态回到 8.8-12.4 s | **已消除**（§1.3） |
| 模型编译（comfy-compiler） | 算子/图 | 两侧都没开：ComfyUI argv 无 compile 开关，引擎不编译 | 未动（批次 4） |
| 注意力后端 / RoPE 逐次重算 | 算子 | 未动 | 未动（批次 4） |
| fp8 慢 | 算子/装载 | 未定档（ComfyUI 侧 fp8 档本轮未测） | 未动（批次 4） |
| VAE 解码整块 vs tile | 算子/内存 | int8 0.02 s、bf16 0.02-0.16 s（2048² 级输出未测） | 未动（批次 5） |
| 装载带宽（pinned / 非阻塞 / 预取） | 政策 | **已落地（批次 3）**：pinned 宿主缓冲常驻复用（首次页锁定 4.6-7.5 s → 复用 0.58 s）；升回走 non_blocking + 阶段内 sync（口径不虚报） | **已兑现**；int8 量化件的 qdata 仍是非 pinned（`pin_memory()` 会被 layout 重建挡下）→ 批次 4 |

## 7. 已知未收口（挂账）

- **批次 4 候选**（批次 3 已收官）：① int8 量化件的 pinned 上传（`QuantizedTensor.pin_memory()` 撞
  `group_size` 重建 bug，得直接对 `_qdata` 做 pinned 影子）；② 注意力后端 / RoPE 逐次重算；
  ③ fp8 档定位（引擎 2.59 s/步 vs int8 0.256 s/步）；④ 引擎每发 TE 重编码 0.29-0.30 s
  （ComfyUI 侧同 prompt 是节点缓存跳过的，口径要在脚注里一直标着）。
- **`1024x1408` 两侧都未测**（本轮只跑 832x1216）。bf16 引擎峰值 19771 MiB 已贴近 24G 边缘，
  该档要先定 `denoiser_residency` 的降级行为（门控只在**要搬张量**且余量不足时退 cpu，正好可以拿来测）。
- **fp8 档跨侧未配对**：ComfyUI 侧 `weight_dtype=fp8_e4m3fn` 能跑（只是本轮没跑）。
- **ComfyUI 的 TE 编码成本没进基线数字**（节点缓存跳过）：要配对就得改工作流（每次换 prompt）
  或用 `--free` 每轮清缓存；本轮不动它，只在脚注里标注，免得把"少跑一段"读成"更快"。
- **全量 pytest** 上版在 RAM 饥饿下跑到 ~68% 进程消失；clean 环境已具备，待补全量绿灯证据
  （引擎快线子集本轮 `pytest_exit=0`，`ruff` 对改动文件全绿）。
- **`window_dirty` 判据要重写**（§5.4 第 3 条）：脏线必须按"本腿自己的峰值"抬，否则必然误报
  （已加 `--dirty-above-mib` 显式口，默认公式仍只抓"别人的模型"）。

## 8. 本轮结论（能读到什么、不能读到什么）

- **能读到 0（批次 3 收官）**：去噪器驻留把热轮从 **8.75 → 3.49 s（int8，−60%）** /
  **15.2 → 4.66 s（bf16，−69%）**；`loads.denoiser` **1→2→3 → 1→1→1**；
  `denoiser_residency` int8/bf16 都是 **`vram`**（真留卡，零搬运）；
  峰值 +12 / +8 MiB；int8 三条与 bf16 三条 sha256 逐位不变。
  跨侧端到端差由 **5.4× / 6.7× 落到 1.7× / 1.5×**，逐项归因见 §5.6。
  顺带修掉三个真 bug：`vram` 档因单位错配从来没生效；bf16 解码的 5 s 悬崖是自家池碎片；
  "留卡"被当成"要从 CPU 升回"来门控（`cuda` vs `cuda:0` 判据同批修）。
- **能读到 2（差距归属，本轮最重要的产出）**：跨侧端到端差 **5.4×（int8）/ 6.7×（bf16）**，
  但把装载段剥掉后算子段只差 **1.6× / 1.2-1.3×** —— **差距主体是"去噪器每发重读"这条政策
  （int8 6.05 s，占 55%）**，不是算子。批次 3 的落点由此明确：先拿装载，再谈算子。
- **能读到 3（自检与真值）**：出厂关掉首步双前向只省 ≈0.3 s（3%），但产物级证明仍然在
  （`first_step_bitwise=True` 只在显式要证时付钱）；测量环境本身被"Strata 自动重载"污染过，
  已用探针定量并改用 clean 态复测（§1.3）。
- **不能读到**：绝对性能结论（两侧 torch 版本不同：`2.13.0+cu132` vs `2.10.0+cu130`、
  ComfyUI 走 `cudaMallocAsync`、引擎走原生缓存池）；`1024x1408` 与 fp8 档的跨侧差；
  ComfyUI 的 TE 成本（节点缓存跳过）；批次 4/5 的算子优化空间（注意力后端、tiled decode）。
- **下一发**（批次 3 第一刀）：去噪器 CPU 常驻 + pinned staging 常驻复用，
  同表读 `load_counts.denoiser 1→1→1`，热轮目标 ≤ 6 s；若兑现，端到端差距应落到
  **≈2.9×（int8）/ ≈1.5×（bf16）**，剩下的才是算子账。
