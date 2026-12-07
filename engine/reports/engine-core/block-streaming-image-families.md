# 图像家族块级流式（自动降档）——落地与 krea2 实测（2026-12-07）

推翻 `comfyui-loading-comparison.md` §5「不借鉴权重 patching 流式装载」的原判断：引擎现在对
**全部图像家族**（DiT + TE 双角色）做块级流式**自动降档**——显存放不下才流，降档显式落账。

## 1. 机制（家族中立）

- **判定**：装载前 `core/session.py:_decide_stream_mode` 用 `quant/size.py:estimate_resident_bytes`
  （safetensors header 估常驻体积，不装载）+ margin 对比可用显存（`torch.cuda.mem_get_info` 口径）：
  放得下 = `resident`（整副驻卡，旧行为），放不下 = `block_stream`（块组住宿主内存、前向逐块上卡/归还，
  峰值 ≈ 单块 + 激活）。margin 初值 `STREAM_MARGIN_MIB=3072`，待流式验收实测标定（见 §4）。
- **声明**：可流式角色集 = `FamilySpec.stream_roles`（默认 `("dit", "te")`；词表住家族声明，核心不写
  角色字面量）。流式常开自管的视频家族声明 `stream_roles=()`，排除在自动决策外（避免恒流式被误记账）。
- **基座**：`quant/streaming.py` —— `place_streaming`（非块组直接子模块 + 根挂 Parameter/buffer 常驻上卡，
  QT blob 走 `move_qt_weights`；块组挂 forward pre/post hook 逐块搬运）+ `attach_streamed_groups` /
  `remove_streaming`。与 MiniMaxH3 常开流式同构，复用同一套钩子。
- **显式落账**：判定模式写 `session.info["<role>_load_mode"]`（`resident` | `block_stream`），经顶层
  metrics（`dit_load_mode` / `te_load_mode`，无核心决策时为 None）与 sidecar 双落；`streamed` 标记同步
  进 `session.info`，供驻留政策识别。
- **驻留政策交互**：流式角色对 `keep_role` / `promote_roles` 是另一套语义——块组本来就住宿主内存、
  hook 逐发搬运，整副搬卡/搬内存都是错的（破坏布局 / 虚报显存节省）：`vram` 档降级为 `cpu` 落点且
  `freed=0`（没搬张量就没有显存节省可报），`off` 照常释放，`promote_roles` 跳过流式角色。
- **验证开关**：`NEO_DIT_STREAM` / `NEO_TE_STREAM` = `1` 强制流式、`0` 强制驻卡、未设 = 自动
  （验证逐位对账与小卡模拟用，不进请求契约）。

## 2. krea2 GPU 实测（24G 卡，512×512 / 8 步 / seed 42）

显存窗口纪律全程遵守：`scripts/harness/gpu_window.py --mode=unload --hold-down`（Strata 让卡、跑完恢复），
窗口账本 `reports/gpu_window_parity_krea2.json`（PASS）。

| leg | dit/te 落档 | 峰值显存 | 平均步时 | PNG SHA256 |
|---|---|---|---|---|
| auto（干净卡） | resident / resident | 12.71 GiB | 0.121 s | `DFFEB81F…415D5F` |
| 强制流式 | block_stream / block_stream | **1.79 GiB**（≈1/7） | 1.181 s | 同上 |
| 强制驻卡 | resident / resident | 12.71 GiB | 0.112 s | 同上 |

- **逐位对账通过**：三 leg PNG 字节级一致
  （`DFFEB81F72E1C59BE79AB8E8EA7945F7933899C94410AF6B59B278BFE9415D5F`），轨迹 6 位小数一致、通道统计一致。
- **自动降档无误触发**：干净 24G 卡上 auto = resident/resident（旧行为零回归）；流式峰值 1.79 GiB ≈
  单块 + 激活，量级符合设计。
- **流式代价量化**：步时 ≈10.5×（0.112 → 1.181 s/step）——「早流式只慢不 OOM」的实际价格，
  作为 margin 标定与小卡取舍的基线数字。
- 证据落点：`reports/engine/parity_{auto,stream,resident}_krea2_512x512_42.{png,json}`。

## 3. 估计器修正（同日）：bf16 档翻倍误计

`estimate_resident_bytes` 原实现对 bf16 档无条件 ×2——对 1 字节码件（int8/fp8 反量化档）正确，
但 **plain bf16/fp16 件本来就是 2 B/参，×2 = 翻倍误计**：z_image/moss 的默认 plain bf16 资产
（DiT ≈12.1 GB）会被估成 ≈24.2 GB → 干净 24G 卡上**误降档**（正是原 §5 担心的误触发场景）。

已改为按 header dtype 折算每参数 2 字节：BF16/F16 ×1、F32 ÷2、1 字节码件（I8/U8/F8_*）×2、
未知 dtype 按 1 字节算（保守高估，偏向早流式）。量化件（krea2/qwen21 的 int8/fp8 发）判定不变。
测试：`tests/test_quant_streaming.py`（plain bf16 不翻倍 + dtype 折算新用例）。

## 4. 待办

- **z_image / moss GPU leg 未跑**：接线与 krea2 同构（共享基座 + 家族各自块组属性：`layers` / `transformer_blocks`），
  但逐家族对账证据未落；z_image 还会走一遍流式角色的 `keep_role` 驻留拦截路径（`vram`→`cpu` 落点）。
- ~~**qwen21 被既有回归挡住**~~ **已修（2026-12-07）**：transformers 5.26 的视频栈门控回归
  （`build_processor` 撞 dummy `VIDEO_PROCESSOR_MAPPING`）影响整族装载（processor 无条件装配，
  t2i 与参考图都卡死），非流式改造引入；根因链、修复、回归测试与 GPU 两腿证据见
  `images/qwen21-processor-transformers526.md`。qwen21 的流式 GPU leg 仍待跑（见上条）。
- `STREAM_MARGIN_MIB=3072` 待实测标定：krea2 TE（fp8_scaled 件）在 int8 档被低估（估 ≈4.5 GB vs 实际常驻
  ≈8 GB）——24G 卡上由 TE-first 分阶段装载吸收，小卡上线前必须标定。
- LoRA × 流式交互（CPU 常驻权重上的 bake 路径）未 GPU 验证。