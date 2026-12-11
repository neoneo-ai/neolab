# DiT compile / CUDA-graph spike —— basalt 杠杆能不能借（2026-12-11）

一次性 spike（`scripts/spike/dit_compile_spike.py`，归档不进门禁）。问题：basalt（LLM Blackwell 引擎）
的快有一半来自「图捕获重放 + 手动融合核」，neolab 出图是 eager Python + 逐步逐核 launch——这套能不能借到
neolab 的图像 DiT 上、借多少、破不破逐位口径。

## 环境

- 卡：RTX 5090 D v2（sm_120，Blackwell），干净卡窗口 `gpu_window.py --perf`（Strata 让卡、跑完恢复，三轮均 `gate=ok`）。
- 模型：krea2 turbo DiT，`quant=int8`（resident，12.56 GiB，224 量化 linear + 206 plain），28 blocks，
  512×512（latent 64×64 → 1024 image tokens），合成 context [1,128,30720]，8 步。
- torch 2.15.0+cu132。解释器：仓库根 `.venv`。
- 口径：合成形状正确输入隔离 DiT 前向本身（不装 TE/VAE）；各腿喂同一批输入比输出；逐步墙钟每步 `cuda.synchronize`（与 `core/sampler.py` 同口径）。

## 数字（mean step，ms/step；8 步）

| 腿 | mean ms/step | vs eager | 逐位一致 | 备注 |
|---|---|---|---|---|
| eager（基线） | 80.44 | 1.00× | — | RoPE `pe_embedder` 每步重算 3.10ms（3.86%） |
| rope_hoist | 78.86 | 1.02× | ✅ max_abs=0.0 | 把恒定 freqs 缓存出逐步循环；中位 ~77（step3 有一次 91ms 分配毛刺拉高均值） |
| **manual_cudagraph** | **73.62** | **1.093×** | ✅ **max_abs=0.0** | rope-hoist 前向手动捕获成 CUDA graph、逐步重放；capture 仅 0.041s；步时最稳（73.4–74.0） |
| compile_default（inductor） | 70.56 | 1.14× | ❌ rel=2.17% max_abs=0.3125 | compile 40.42s（一次性/形状）；融合改 reduction 次序 → 破逐位 |

异常标记（按 AGENTS.md「odd numbers」口径）：
- inductor 快 14% 但**不逐位**（rel 2.17%）——这是速度↔确定性的真实取舍，不是 bug。
- `dynamo.graph_break` 计数取回是空 `{}`（计数器不可用），故**无法引用具体断裂数**；但 inductor 仍编译成功并提速，说明它把量化 linear 当不透明外部核、融合了周围 elementwise。
- rope_hoist 的 step3=91ms 是一次性毛刺（缓存分配/GC），中位数才是真值。

## 结论：借哪条、不借哪条

**借（推荐）：basalt 的「图捕获重放」杠杆，用手动 CUDA graph 落地，不用 torch.compile。**
配方两步，合起来 ~9% 提速、**逐位不变**、capture 0.04s、不要 C++ 工具链：
1. **把每请求恒定的计算挪出逐步循环**：krea2 的 RoPE 频率表（`parts/krea2/dit.py` 的 `EmbedND`/`rope`）
   只依赖形状（image grid + text 长度），却在 forward 里**每步重算**，且 `rope()` 还在 CPU 上跑 fp64 einsum 再搬回卡
   （`dit.py:97`）。缓存它 = 既省 ~2–4% 又是 CUDA graph 捕获的前置（CPU 搬移进不了图）。
2. **把 resident DiT 前向捕获成 CUDA graph，逐步重放**：新 sigma（与 context）拷进静态缓冲再 `graph.replay()`。
   重放消掉每步的 Python dispatch（224 个量化 linear 的 `__torch_dispatch__`）+ 逐核 launch 开销 —— 这正是
   basalt `batching.md:46-48`「capture one graph per composition, replay at any positions」的同一条。
   实测重放**逐位同 eager**（max_abs=0.0），且步时抖动最小（图重放确定性）。

**不借：torch.compile / inductor 融合法。** 它确实更快（14% vs 9%），但：
- **破 neolab 的硬判据**：bf16 融合改 reduction 次序 → 输出 rel 2.17%、非逐位。引擎的 `first_step_bitwise` /
  `bitwise_reproducible` 是显式失败级口径（`core/image.py`、`m6_engine_smoke`），这 4% 额外提速换不来确定性。
- **要 host C++ 编译器**：venv 的 PATH 没有 `cl`（inductor 编 C++ wrapper 要它）；spike 里 bootstrap 了 VS 2022
  BuildTools 的 vcvarsall 才跑通。生产环境得先把工具链上 PATH。
- **40s/形状的编译税**：单发 8 步图采样才 ~0.6s，编译 dominate；只有同分辨率连发很多发才摊得平。
- 根因：`QuantizedTensor` 是 `__torch_dispatch__` 张量子类、未实现 `_stable_hash_for_caching`（torch 自己警告
  「For PT2-compatible tensor subclasses…」），dynamo 追踪它只能当不透明核/断裂。**手动 CUDA graph 不经 dynamo**、
  直接捕获 eager 核，所以反而 capture-safe 且逐位——这是「借 basalt 杠杆」该走的路，而不是 torch.compile。

## 落生产的 caveat（spike 没覆盖、上线前必须处理）

1. **只适用于 resident DiT**：图要静态地址，与块级流式（`block_stream`，小显存/大模型档）冲突。krea2 int8 在 24G 卡是 resident，正好；流式档拿不到这 9%。
2. **静态形状 = 每 (分辨率, text 长度) 一张图**：image token 随分辨率定，但 **context（文本）长度随 prompt 变**。
   变长要么 pad/分桶到固定长度、要么按长度各捕一张（capture 0.04s 很便宜，但缓存图吃显存）。basalt 用「row-tagged
   window + 每 composition 一张图、上限 128」正是解这个；neolab 侧要做图缓存键 = (resolution, seq_bucket, lora_set, attn)。
3. **LoRA 要在捕获前注入/烘焙**：图引用捕获时刻的权重；采样期才挂 LoRA 会让图指向旧权重。
4. **sigma/context 逐发变**：靠静态缓冲 `copy_` 进新值再 replay（spike 已验 sigma 重放逐位正确）。

## 顺带量到的便宜收益

- **RoPE 频率表缓存**（配方第 1 步单独做）：~2–4%、逐位不变、不碰 CUDA graph、不要工具链。是最低风险的先手。
  落点是 `parts/krea2/dit.py` 的 `EmbedND`（按 ids 形状缓存），家族中立地说是「把每请求恒定的位置编码挪出逐步前向」。

## 不可借（诚实边界，与首轮分析一致）

- 投机解码 / drafter、KV cache 量化：自回归 LLM 专属，扩散非自回归、无跨步 KV cache。
- MoE expert 分层 / router：krea2 DiT 是稠密。
- TMA / window_gemm / expert tiling：深 Blackwell CUDA 数据搬移，Python 侧借不动（除非 comfy_kitchen 暴露）。

## 复跑

```
..\\.venv\\Scripts\\python.exe scripts\\harness\\gpu_window.py --perf -- `
  "D:\\Work\\projects\\neolab\\.venv\\Scripts\\python.exe" scripts\\spike\\dit_compile_spike.py `
  --size=512 --steps=8 --quant=int8
```
逐腿明细：`reports/dit_compile_spike_int8_512.json`。窗口账本：`reports/gpu_window.json`。