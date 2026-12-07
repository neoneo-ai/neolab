# M6：Neo-Engine-Lab 图像引擎（家族插件核心 + 进程内 API + aiohttp 服务）

引擎核心不认识任何家族名：一个家族 = `src/neolab/engine/families/<id>.py` 里的一个 `FamilySpec`，
核心只读 spec 的 7 个钩子（detect / cfg_from_header / load_assets / condition / prepare_latent /
predict / decode）与 3 份口径（LatentSpec / SamplingSpec / Capabilities）。能力位不足、家族认不出、
sampler/scheduler 不在家族集合内、出图 nan/inf/平坦，全部是显式 `EngineError`，没有静默降级。

产物件：`src/neolab/engine/{manifest,api,server,registry,schema,sampler,session,image,jobs}.py`、
`src/neolab/engine/families/{base,krea2,qwen21}.py`、`scripts/m6_engine_smoke.py`（G5 冒烟）、
`scripts/m6_summary.py`（判定表）、`docs/engine_api.md`（路由与错误码契约）、
`tests/test_engine_families.py` / `test_engine_api_schema.py` / `test_engine_server_routes.py`。

## 1. 口径（逐条对齐已验范本）

| 环节        | 范本（`scripts/m5_a3_e2e.py` / `m5_a4_e2e.py`）      | 引擎实现（家族插件）                              |
|-------------|------------------------------------------------------|---------------------------------------------------|
| sigma 表    | Krea2 `simple_sigmas`；Q21 `linspace(1,1/N,N)` + mu 动态 shift（exp 式） | `SamplingSpec.sigmas`：Krea2 走 simple，Q21 `q21_sigmas`（`shift>0` = ComfyUI `ModelSamplingDiscreteFlow`，`shift<=0` = 范本 mu） |
| timestep    | `bf16(sigma*1000)/1000`                              | `qwen21.predict` 同式（差 1 ULP 会累积到出图）    |
| 预测切片    | 参考段在前，`out[:, -target_tokens:]`                | `predict` 取后段，`x_full = cat([ref_tokens, x])` |
| CFG         | `neg + cfg*(pos - neg)`（范本 `do_true_cfg`）        | 同式，在 bf16 上算                                |
| 目标槽展开  | `img_mask` 目标位 4x 展开                            | `append_target_slots(r["img_mask"], target_tokens)` |
| 参考图      | 32 对齐归一面积 + LANCZOS，视觉路 RGBA 压白底，VAE 路 4 通道 | `condition()` 用 `ref_size`/`encode_te_image`/`image_tensor`，`ref_resolution` 可调 |
| 装载        | 量化直挂（int8 不展开成 bf16）                       | `load_assets` 按角色分阶段装载，常驻字节写进 sidecar |

## 2. G5 出图判定表（`scripts/spike/m6_summary.py` 生成，见 `validation.md`）

| 报告                    | 家族   | 尺寸    | 步  | 参考 | s/步  | 条件 s | 峰值 MiB | 判定 |
|-------------------------|--------|---------|-----|------|-------|--------|----------|------|
| M6_smoke_krea2_256      | krea2  | 256x256 | 4   | 0    | 0.159 | 1.351  | 22873    | PASS |
| M6_smoke_krea2_576      | krea2  | 576x576 | 8   | 0    | 0.230 | 1.279  | 22873    | PASS |
| M6_smoke_krea2_refs2    | krea2  | 576x576 | 8   | 2    | 1.808 | 8.231  | 29410    | PASS |
| M6_smoke_q21_1step      | qwen21 | 512x512 | 1   | 0    | 0.826 | 1.785  | 31468    | PASS |
| M6_smoke_q21_256        | qwen21 | 256x256 | 4   | 0    | 0.402 | 1.755  | 31468    | PASS |
| M6_smoke_q21_512        | qwen21 | 512x512 | 25  | 0    | 0.131 | 1.733  | 31468    | PASS |
| M6_smoke_q21_refs       | qwen21 | 256x256 | 8   | 2    | 0.724 | 4.906  | 31468    | PASS |

判据：首步双前向逐位同（`first_step_bitwise`）、非平图（最大通道 std ≥ 1e-3 且 PNG > 1KiB）、
同 seed 换 prompt 逐像素平均绝对差 > 12、同参数两遍 PNG 字节逐位同、带参考时同 prompt 的无参考腿
画面差 > 12。7 条全 PASS。

## 3. 显存账（`session.snapshot` 逐阶段 reserved，MiB）

| 腿                | denoiser_load | condition_load | condition | step0..stepN | sampling | decode |
|-------------------|---------------|----------------|-----------|--------------|----------|--------|
| q21 512x512 25 步 | 6924          | 31510          | 31534     | 7172（平）   | 7172     | 9714   |
| krea2 576x576 8 步| 12960         | 22998          | 23028     | 13704（平）  | 13704    | 14828  |
| krea2 576 双参考  | 12960         | 23010          | 29552     | 21172（平）  | 21172    | 21788  |
| q21 256 双参考    | 20236*        | 31538          | 31560     | 13292（平）  | 13292    | 13378  |

> 前两行是 meta 骨架改造后重测的（`M6_smoke_q21_512.json` / `M6_smoke_krea2_576.json`，均取 leg 0；
> 改造前基线留在 `M6_baseline_*.json`）。带 `*` 的两行是改造前的侧车、没重跑——q21 那两条腿用同一份
> DiT，`denoiser_load` 会同样落到 6924。
>
> 侧车快照自 2026-11-27 起逐腿 `deepcopy`：此前 `legs[i].session` 存的是活 dict 引用，跑完 leg 1
> 会把 leg 0 的记录改写成终值（leg 0 的 `denoiser_load` 会被读成 leg 1 的数）。

采样期 reserved 全程平（无逐步增长），解码前卸去噪器给 VAE 腾位。

## 4. 关键判定

- **核心必须兜底推理模式**：家族 `predict` 漏 `no_grad` 时，autograd 图逐步累积，q21 512x512 采样期
  显存从首步一路涨到 OOM（`reports/_q21_mem.py` 实测 alloc 逐步 5 GiB 级增长）。修法在核心：
  `sampler.sample` 整个循环包 `torch.no_grad()`，家族侧 `predict` 也各自包一层。修后采样期 reserved
  全程平（上表）。
- **装载顺序 = 显存账的关键**：去噪器装载要吃掉一段全模型量级的瞬态，必须在全空卡上先装，再装 TE 编
  条件，编完卸 TE（`empty_cache` 后 reserved 从 31.5 GiB 回落到 13.3 GiB），采样期只留去噪器，解码前
  卸去噪器。旧顺序（TE 先、去噪器后）采样期 reserved 25.3 GiB、步时 3.7s；新顺序 1.14s（256x256 双参考）。
- **瞬态的来源是骨架实体化，不是反量化**：int8 请求档全程不反量化（量化码直挂 GEMM），只有 `bf16`
  档反量化且逐张量流式。2.1 的装载器早先把 7B 的 bf16 骨架整块实体化在卡上（13.25 GiB，≈2x 常驻的
  7.25 GiB 常驻），再被 int8 码逐张量替换——`denoiser_load` 那段 20236 就是这么来的。改成 meta 骨架
  逐张量落地（`quant/mount.py:build_empty(param_device="meta")` + `put_param`）后它落到 6924，
  `resident_bytes.denoiser` 与所有下游阶段逐位不变。krea2 一直走 meta 骨架，所以没有这一段。
- **Windows 上 `expandable_segments` 不支持**（PyTorch 自述），段取整使 reserved 高于常驻；条件阶段
  TE+DiT 同驻时 reserved 31.5 GiB > 卡 24.45 GiB，靠 WDDM 超配跑通（`free=0`）。Linux 上这条会直接
  OOM，`ref_resolution` 降到 512 是当前的安全阀。
- **全分辨率要用分段注意力**：flex 处理器未编译时张开全量注意力矩阵；`attn=segmented` 走逐段 SDPA。
  schema 只接受 `flex`/`segmented`，其他值 = `attn_unsupported`。
- **每步计时要同步 GPU**：`per_step` 不做 `torch.cuda.synchronize` 时 512x512 报 0.07s/step（排队假数）。
  核心在每步后同步，`step_seconds` 才是真数。
- **参考生效的门槛随参考数走**：krea2 的 SigLIP 风格路单张参考的画面差 10.46（< 12），双张 > 12。
  冒烟口径固定双参考，单张的数留在 `M6_smoke_krea2_refs.json` 记录里。

## 5. 复现命令

```powershell
# 单条冒烟（G5 判据 + 显存账 sidecar）
python scripts/m6_engine_smoke.py --family=qwen21 --size=512x512 --steps=25 --seed=0 --attn=segmented
python scripts/m6_engine_smoke.py --family=krea2 --size=576x576 --steps=8 --seed=0
python scripts/m6_engine_smoke.py --family=qwen21 --size=256x256 --steps=8 --seed=0 --limit=1 `
  --attn=segmented --ref-resolution=512 `
  --ref=reports/samples/M6_smoke_q21_512_0_qwen21_512x512_0.png,reports/samples/M6_smoke_q21_512_1_qwen21_512x512_0.png
# 判定表（扫 reports/M6_smoke_*.json）
python scripts/m6_summary.py
# 显存/步时诊断
python reports/_q21_mem.py
# 服务（契约见 docs/engine_api.md）
python -m neolab.engine.server --host=127.0.0.1 --port=8765 --device=cuda
# GPU 显存窗口（与本机 LLM 服务共卡；功能冒烟用默认全卸载，性能测量必须 --perf）
python scripts/harness/gpu_window.py --dry-run -- python scripts/harness/lokr_gpu_check.py
python scripts/harness/gpu_window.py --reserve-mib=20000 -- python scripts/harness/m6_engine_smoke.py `
  --family=krea2 --size=576x576 --steps=8 --limit=1 --baseline --out=K2_lokr `
  --lora=F:/models/loras/krea2/girlslike/girlslike_krea2_syq.safetensors:0.8
python scripts/harness/gpu_window.py --perf --min-free-mib=20000 -- python scripts/harness/m6_engine_smoke.py `
  --family=krea2 --size=1024x1024 --steps=12 --limit=1 --out=K2_perfA `
  --lora=F:/models/loras/krea2/girlslike/girlslike_krea2_syq.safetensors:0.8
# 量 LoKr 开销要跑两条独立进程（同参数，A 带 LoKr / B 不带）；末次跑要恢复，前面几轮可 --keep-down
python scripts/harness/gpu_window.py --perf --min-free-mib=20000 --keep-down -- python scripts/harness/m6_engine_smoke.py `
  --family=krea2 --size=1024x1024 --steps=12 --limit=1 --out=K2_perfB
# LoKr 语料门（header-only，无 GPU）/ LoKr GPU 检查（一条 6144x6144 件，不占整模）
python scripts/harness/lokr_corpus_scan.py
python scripts/harness/lokr_gpu_check.py
```

## 6. 单测

`python -m pytest -q` = 94 passed（~60s）。新增三条引擎套件：家族门（detect/cfg 反解/sigma 公式/
能力位/显式失败）、API+schema 契约（未知字段、能力位不足、`family=auto` 反解、路由入队前校验）、
服务端路由（`RouteTableDef` 全表 + 错误码映射，HEAD 路由过滤）。

## 7. 遗留

- 条件阶段 TE+DiT 同驻在 Linux（无 WDDM 超配）会 OOM；`ref_resolution` 安全阀与"先装去噪器"顺序
  只在 Windows 实测过。
- q21 512x512 双参考只跑到 8 步（256x256）；512x512 双参考的 25 步全长未跑。
- LoRA/LoKr 注入三族都已实现（`capabilities.lora=True`：krea2 含 LoKr w1/w2 与 `_a/_b`，见
  docs/engine_api.md「LoRA 注入」）；img2img、controlnet、outpaint、mask 编辑、video 的能力位为 False，未实现。
- Neo-Studio 侧的翻译表（`nodes_unsupported` 命中 -> `node_unsupported`）在 Neo-Studio 仓库查，
  本层只出清单。
- `reports/_q21_mem.py` 是显存诊断探针，未进单测。

## 8. GPU 显存窗口 + LoKr 实测（2026-11-29，5090D 24G，与 Strata 共卡）

四条窗口运行全 PASS（`reports/gpu_window_{func,perf,perfA,perfB}.json`，开窗前 Strata
`vram_free_mib=2055`、`expert_cache_mib=12982`）：

| 运行 | 模式 | 窗口内 free | 任务 rc | 恢复 | 恢复耗时 |
|------|------|-------------|---------|------|----------|
| 功能冒烟 `K2_lokr`（576x576/8 步/`--baseline`） | `auto`→elastic | 22839 MiB | 0 | `POST /v1/vram {null}` 200 | 0.63 s |
| 性能冒烟 `K2_lokr_perf`（1024x1024/12 步/`--perf`） | unload | 22839 MiB | 0 | `POST /load` 200（idle） | 21.58 s |
| 独立腿 A（带 LoKr，`--keep-down`） | unload | 22839 MiB | 0 | 跳过 | — |
| 独立腿 B（无 LoKr，末次恢复） | unload | 22839 MiB | 0 | `POST /load` 200（idle） | 14.32 s |

> **开窗前 `mem_get_info` 就报 ~21.2 GiB free**（Strata 的 expert cache 映射不计入驱动空闲数），
> 弹性开窗净增只有 ~1.5 GiB（21284→22839）。门禁数不能单独证明「跑得动」：开窗的真实作用是收回弹性预留/
> 整模卸载，让采样期不被 Strata 抢占（条件段 `free=0` 的 WDDM 超配）。恢复代价：弹性 0.63 s，全卸载 14~22 s。
>
> **弹性窗口会把 Strata 压扁**：`reserve_mib=20000` 把 expert cache 从 13068 MiB 压到 **1024 MiB**
> （`tmp/girl.log`），窗口内 nvidia-smi 只报 14441 MiB free，全卸载窗口报 22108 MiB —— 窗口期间 LLM 的
> prefill 明显变慢。因此 `gpu_window.py` 的 `auto` 已改成**默认全卸载**，弹性只显式 `--mode=elastic` 要。
>
> **恢复不能只看 `/load` 的 200**：全卸载后 `/load` 0.01 s 就回 `loaded`，而 expert cache 填回要 **145 s**
> （`reports/gpu_window_restore.json`：cache 6548→12960 MiB，`vram_free_mib_after=2116`，`state_after=reading`）。
> 恢复门禁已加「cache 填回 ≥60%（`cache_refilled`）」；热身期间跑下一个任务会抢显存（实测 1.0 s/步 → 10~24 s/步）。
>
> **新 schema 下恢复门禁如实报 unavailable，不假 PASS**（2026-11-29 `K2_girl2_trig`）：`/metrics` 顶层 `engine`
> 已不带 `expert_cache_mib`/`vram_elastic`，恢复段与填回数都读不到 —— `cache_gate="unavailable"`（而非假 PASS）；
> 弹性 reserve 响应 body 才带 `expert_cache_full_mib`（弹性路径可据此做 ≥60% 判据）。girl2 触发词重跑：mode=unload，
> 窗口 104.84 s（free=22839 MiB），restore ok=True 11.32 s（cache_gate=unavailable），free=22839 MiB，task_rc=0。

LoKr 与角色 LoRA 的画面差（同 seed 同 prompt，`--baseline` 对照腿）：风格 LoKr
`girlslike_krea2_syq`@0.8 = **6.136**（1024x1024，旧默认提示词）→ 同 prompt 未触发词（young-woman prompt，`K2_girl2`）= **10.97** → 加触发词 宋雨琦（`K2_girl2_trig`，中文触发词+英文场景）= **15.143**；角色 LoRA `krea2_关晓彤`（rank16，`forms {lora:256}`，
`scale = alpha/rank = 2.0`）@1.0 中文提示词 = **47.848**。判据 `>1` 都过，肉眼可见度差一个量级 ——
风格类 LoKr 在题材不匹配的提示词下几乎看不出来（老人提示词 + 年轻女孩 LoKr），肉眼检查必须配提示词。
`K2_gxt` 那条的步时（10.0 / 23.99 s/步）不能当开销读：它跑在 Strata 刚 `/load` 完的争抢窗口里，
同参数在干净卡上是 0.9~1.0 s/步。

LoKr 注入（`girlslike_krea2_syq.safetensors` @0.8，int8 convrot 基座，256 个目标）：
`bypass 224 / baked 32 / forms {lokr:256} / unmapped 0` — 量化权重全走前向旁路，32 个非量化权重走 bake。
功能腿判据全 PASS，含 `lora_changed_image_gt1`：原始默认提示词 **4.619**（576x576）、**6.136**（1024x1024）；未触发词重跑（young-woman prompt，`K2_girl2`）**=10.97**；加触发词 宋雨琦（`K2_girl2_trig`）**=15.143**，channel_std [0.703,0.667,0.673]（未触发词 [0.540,0.476,0.450]）。
LoKr 效果细，阈值定 `>1`（`>12` 是参考图口径，会把 LoKr 判成「没生效」）。

LoKr 开销 = 两条独立进程的同参数腿（1024x1024/12 步/seed 0，同一整模卸载窗口）：

| 腿 | s/步 | 条件 s | 采样期 reserved | decode | 峰值 |
|----|------|--------|-----------------|--------|------|
| A 带 LoKr | 1.006 | 1.351 | 15618 MiB | 18906 MiB | 22873 MiB |
| B 无 LoKr | 0.924 | 1.431 | 13708 MiB | 18084 MiB | 22873 MiB |
| 差 | **+0.082（+8.9%）** | -0.08 | **+1910 MiB** | +822 MiB | 0 |

`lora_apply` 快照 14098 MiB（B 腿的 `denoiser_load` 12960）= LoKr w1/w2 常驻 +1138 MiB；峰值由解码段决定，两腿同 22873 MiB。

> **同进程 `--baseline` 不能用来量 LoKr 开销**：对照腿跑在 LoRA 腿之后，`peak_bytes` 是会话累计峰值
> （`K2_lokr` 基座腿报 25999 MiB > LoRA 腿 22873 MiB），步时也被卸载/重载与分配器状态污染 —— 它报
> `lora_step_delta_s=-1.795`、`lora_peak_delta_mib=-3140.2`，符号都是反的。量开销必须跑 A/B 两条独立进程。
> 另：`--engine-session-unload`（采样前卸 TE）把 1024x1024 步时从 1.006 s 压到 0.696 s（`K2_lokr_perf`），
> 显存余量对步时的影响比 LoKr 开销本身更大。

无 GPU 侧的门：`lokr_corpus_scan.py` = 43 个 LoKr 文件 / 11008 对 / 全映射 / 0 拒收 / 0 未映射
（`forms {direct: 11008}`）；`lokr_gpu_check.py`（一条 6144x6144 件，不载整模）= 旁路逐位等于稠密
`torch.kron(w1,w2)`、摘 hook 后输出逐位还原、int8 基座走旁路且 release 后钩子清零且基座仍是量化码。
本轮全量单测 `python -m pytest tests -q` = **272 passed**（182 s，零 GPU）。
