# 注意力后端（flex / flex_fused / sage / sol）

> 从 [`engine_api.md`](engine_api.md) 拆出的二级文档：`engine_api.md` 只留 HTTP / CLI 契约本身。
> 本文是中文主档；英文镜像在同目录 `<name>.en.md`。

## 注意力后端（flex / flex_fused / sage / sol，minimax_h3 可选核）

`attn` 档词表住家族 `attn_modes`（按优先级序），核心只按声明验收；请求 `attn` 留空时取家族**首个可用档**（`default_attn_for`，minimax_h3 = `flex`；flex_fused/sage/sol 为显式可选档）。除原生 SDPA 档外，minimax_h3（pi-H3 家族）
有两档可选注意力核——**都只依赖 `comfy-kitchen`（钉版硬依赖，`constraints/gpu-deps.txt` 在列），
无需新装包**；pip `sageattention` 是可选增强，不是必需。

| 档 | 核 | 依赖 | 装载/前向动作 |
| --- | --- | --- | --- |
| `flex` | 原生最优后端（cuDNN 优先，热子核 `NEOLAB_MINIMAX_HOT_PATH`） | 无（PyTorch 原生） | **缺省档**（原生 SDPA；2026-12-12 长序列 768x1024/1344 真机验收干净） |
| `flex_fused` | 原生 SDPA + comfy_kitchen `rms_rope_split_half_`（per-head RMSNorm + split-half RoPE 融合；块门控残差 `rms_adaln`/`addcmul`） | comfy-kitchen（钉版）+ CUDA | 装载期给 `transformer_blocks` + `token_refiner.refiner_blocks` 换融合处理器；**显式请求档**（长序列尚未验收，缺省不走） |
| `sage` | INT8 稠密 SDPA，双核路径：pip `sageattention>=2.1.1` 在位 -> diffusers 原生 sage 后端（`attention_dispatch`）；缺席 -> `comfy_kitchen.int8_attention`（SageAttention2 式：signed INT8 Q/K/V + block-Hadamard 旋转） | comfy-kitchen（钉版）；pip `sageattention` 可选 | pip 路径：模型侧零改动，`attention_backend("sage")` 上下文切后端；ck 路径：装载期给 `transformer_blocks` + `token_refiner` 换引擎自有 int8 处理器；**显式可选档**（长序列当前数值回退，不作缺省） |
| `sol`  | `comfy_kitchen.sol_attn` 块稀疏注意力（arXiv 2607.24027，CUDA sm_80+） | comfy-kitchen（钉版） | 装载期给 `transformer_blocks[2:]` 换引擎自有 sol 处理器（pi-H3 模型卡配方：前 2 块稠密）；条件前缀行走 sink 精确通道 |

- **融合版是独立参数档**：`attn="flex_fused"` 才走 `rms_rope_split_half_` 融合前向；
  缺省 flex 不受影响。长序列尚未验收（2026-12-12 真机出白片），前端显式选择才启用。
- **核路径选择**（sage）：pip 路径优先（模型侧零改动、既有已验行为），pip 包缺席自动落

- **核路径选择**（sage）：pip 路径优先（模型侧零改动、既有已验行为），pip 包缺席自动落
  comfy_kitchen INT8 核。当前生效路径自证于 `hot_path_status()["sage_kernel"]` 与
  `stats.dit.attn_kernel`（`native` / `pip-sage` / `comfy_kitchen-int8` / `comfy_kitchen-sol`）。
  两族的核内部都走 INT8 量化载体（相对 bf16 稠密有量化损失），档位选择即质量/速度取舍，无静默切换。
- **pip `sageattention` 可选增强的安装口径**：2.x 不在 PyPI（`pip install sageattention` 只能
  解析到 ≤1.0.6 的旧 1.x）——Windows 装 `woct0rdho/SageAttention` releases 的预编译 wheel
  （按 torch/CUDA 选档，另需 triton-windows），Linux 从源码编 `thu-ml/SageAttention`。
  不装不欠：sage 档走 comfy_kitchen 核，sol 档与安装无关。
- **sol 不再依赖 lakonlab**：旧 LakonLab 处理器路径已退役——其 `lakonlab.models` 初始化链硬依赖
  mmcv 1.x（`mmcv.utils.Registry`），Windows + Python 3.13 装不上；comfy_kitchen 核 sm_80+ 即可
  （RTX 5090/sm_120 实测在位）。sol 参数：tau=1.0（模型卡配方）；条件前缀行 = packed 序列连续
  头部（`num_text + n_cond_v + n_cond_a`，text + 锚点/参考行），家族在采样期逐发经 `sol_sink`
  提供，处理器缺 sink 上下文 = 显式拒 `sol_sink_missing`，不静默跑无 sink（条件行被稀疏化）。
- **探测两档**：manifest 透出走**便宜探测**（`find_spec` / 包元数据 / 核可用性，不触发重 import；
  `FamilySpec.attn_probe` 钩子过滤 `attn_modes`——只透当前环境真跑得动的档，前端照此铺选项；
  sage = pip 包在位 OR ck int8 核可用，sol = ck sol_attn 核可用）；请求侧执法走**权威探测**
  （sage pip 路径经 diffusers `_check_attention_backend_requirements`，装了但 import 失败 /
  版本过老也抓）。
- **不静默降级**：显式请求 sage/sol 而环境不可用 = `attn_unsupported`（details 带原因 / 缺的包名），
  `validate_request`（入队前）+ `load_assets`（预装载路径）两道执法，不白装权重、不偷回 dense。
- **会话复用**：缓存键含 `attn`——sol / sage(ck) 模型（换了处理器）与 flex / sage(pip) 模型不互相
  复用（换档 = 整会话卸载重装）。
- **测试位**：`NEOLAB_MINIMAX_ATTN` 可强制指定档（不进请求契约）；强制也跑不了不可用的档
  （执法同 validate）。`NEOLAB_MINIMAX_HOT_PATH=0` 只关 flex 的原生热子核，不影响显式 sage/sol 请求。
- 封装住 `parts/h3/attn.py`（探测 + `apply_sol_attn` / `apply_int8_attn` + `sol_sink`）；sol 的
  DWD 像素精修器（`parts/h3/dwd.py`）本期不接稀疏注意力（保持 padded SDPA，与 dwd.py 移植注释
  一致），sage/sol 都只作用 DiT 采样期注意力。
