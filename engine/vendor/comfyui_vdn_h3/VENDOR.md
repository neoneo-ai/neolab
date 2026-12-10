# VENDOR.md — comfyui_vdn_h3（VDN-H3 运行时补丁 · 纯 PyTorch 子集）

> 立档：2026-12-09。计划：`.kilo/plans/1796782968587-vdn-h3-runtime-patch.md`（R1.1）。
> 决策记录：`engine/reports/vdn-plugin/r0-survey.md` §4 D1/D2。

## 上游

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/Saganaki22/ComfyUI-VDN-H3 |
| 版本 | 1.5.2（本地检出 pyproject.toml；计划文本写 v1.5.1，以盘上为准） |
| registry commit pin | `29ed2a2cdc45d97bdfb54dd6bc43b8ecb7f021b4`（插件示例工作流 `cnr_id/ver` 字段；检出无 .git） |
| 许可证 | Apache-2.0（LICENSE 逐字节随仓） |
| 源检出 | `F:\comfy\Comfyui-WF-2026.8.8\NeoStudio-Minimal-1.6.1\ComfyUI\custom_nodes\ComfyUI-VDN-H3` |

## 子集与逐字节对账（2026-12-09 sha256）

| 文件 | sha256 | 说明 |
|---|---|---|
| `vdn_h3/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 空文件（上游即空） |
| `vdn_h3/branch.py` | `711dcb7d264e90cb2d2f30d8afa2636c5c86416ac64a4200c6f5e63b5c106b32` | VDN 线性支数学：delta-rule 三族 / 双向扫描 / gather / short_conv / alpha 门 / RMSNorm / epilogue / `LinearBranch` |
| `vdn_h3/window.py` | `38a69dce42da005fdfcb023df1589e81487bf3b5236520ce2391256d8ca5b327` | 窗口几何 + grouped SDPA（window_bounds / full_coverage / window_softmax_grouped / 后端优先级链 / LRU scratch 缓存 + 清理钩子） |
| `LICENSE` | `af88f3e31af89ab338f06be42c8094c6adc6f89d7746ad0d91f6029493b2bf7b` | Apache-2.0 全文 |

对账方法：`Get-FileHash -Algorithm SHA256` 源检出 vs 本树，逐文件一致（见上表即证）。

## 为什么只有这两个文件

- 两文件**模块级纯 torch**：branch.py 零 comfy import；window.py 的 comfy import 全部在函数体内
  且带 `ImportError` 回退（上游注释明说「unit tests run without comfy on path」），
  `comfy.ldm.modules.attention` 分支仅在 `transformer_options is not None` 时触达——neolab 恒传
  `None`。即在 neolab 环境可原样导入、原样运行，无需改动一个字节。
- 其余 6 个核心文件（spec / adapters / hybrid / apply / nodes / __init__ 之外的全部）耦合
  folder_paths / comfy.lora / ModelPatcher / PackedLayout / object patches / 节点 UI——按
  r0-survey.md §1.1 的处置在 `parts/h3/vdn.py` 重写，数学与校验面以插件为参照。

## 死代码落档（N2：不移植 fast_kernels / flex）

随逐字节 vendoring 保留、但 neolab **永不启用**的路径（VENDOR.md 落档，防止后人误开）：

- `branch.py`：`_run_compiled` / `_FUSE_OK` / 各函数的 `fuse=` 形参（torch.compile 融合核）。
  计划 N2：fast_kernels 在 8 步 DMD 档实测发散（latent PSNR 17.3dB，插件默认关、仅消融）。
  neolab 调用方一律不传 `fuse=True`、不设 `LinearBranch.fuse_epilogue`。
- `window.py`：`window_softmax_flex` / `_build_window_tables` / `_window_mask_mod`
  （FlexAttention + torch.compile，引入 Triton）。neolab 只用 `attention_backend="grouped"`；
  `attention_backend="flex"` 请求在家族校验层显式拒（`vdn_unsupported`）。
- `window.py::_sdpa` 的 comfy 分发分支：neolab 恒传 `transformer_options=None` → 不可达；
  `comfy.ops` import 带 ImportError 回退 → 无 comfy 环境安全。

## 挂载纪律

惰性 sys.path 挂载（`parts/h3/vdn_vendor.py:ensure_vendor_on_path`）：**模块导入期不碰
sys.path**（引擎门面导入预算 test_startup_import_budget 不受影响），首次真用 VDN 时才挂。
挂载后 `import vdn_h3.branch` / `import vdn_h3.window` 可用；包名 `vdn_h3` 在 neolab 环境唯一
（ComfyUI 检出与本树不同进程，无碰撞面）。

## 再同步口径

上游升版时：重拷子集三件 + LICENSE → 重算 sha256 更新本表 → 跑移植单测
（`tests/test_h3_vdn_math.py` 等，对账窗口/delta-rule/vdn_solve 数学）→ diff 审查 neolab 调用面
是否受上游签名变化影响。vendor 树在 `engine/vendor/`（src/neolab 扫描面外，架构守卫不扫；
R8 口径不受影响）。
