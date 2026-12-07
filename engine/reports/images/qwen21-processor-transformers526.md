# qwen21 整族装载卡死：transformers 5.26 视频栈门控回归 —— 根因与修复（2026-12-07）

## 1. 症状

transformers 升 5.26.0 后（本仓 venv），qwen21 **任何**出图都在 TE 角色装载期抛
`AttributeError: type object 'VIDEO_PROCESSOR_MAPPING' has no attribute '_extra_content'`
（`parts/qwen3vl/te.py:build_processor` → `Qwen3VLProcessor.__init__` → `processing_utils.py:2148`）。
processor 在 TE 角色装载期**无条件**装配（`families/qwen21.py:load_assets`），t2i 与参考图一起卡死。
qwen21 在 2026-12-05 曾 GPU 验绿（`engine-core/comfyui-loading-comparison.md` §7.4）→ 属升级回归，
与块级流式改造无关。krea2 / z_image / moss 不走 processor，不受影响。

## 2. 根因链（逐环实测）

1. **torchvision 缺席是常态**：三处依赖清单（`constraints/gpu-deps.txt` ↔ `engine[gpu]` ↔
   `studio[engine]`）只钉 `torch>=2.9`，torchvision 从不在列；图像处理器走 `Qwen2VLImageProcessorPil`
   回退（transformers 自己的 backward-compat 警告），是许可状态，不是漂移。
2. **5.26 顶层门控**：顶层 `__init__.py` 把 `video_processing_utils`（含 `VideoProcessorMixin`）
   的导出门控在 torchvision 之后；缺席时该名字解析不到（`hasattr` 为假）。
3. **类型检查落空**：`ProcessorMixin.__init__` 对每个必填子处理器做 `check_argument_for_proper_class`；
   `video_processor` 映射到类名 `VideoProcessorMixin` → `get_possibly_dynamic_module` 先查
   `hasattr(transformers_module, ...)` 为假 → 落空后扫五个映射的 `_extra_content`。
4. **扫描撞 dummy**：`VIDEO_PROCESSOR_MAPPING` 在门控环境下是 `DummyObject` 占位类
   （metaclass 的 `__getattribute__` 拦 `_` 前缀键）→ 扫 `_extra_content` 直接 AttributeError。
5. **回填顶层惰性模块无效**（第一次修复尝试的教训）：检查读的不是 `sys.modules["transformers"]`，
   而是 `processing_utils.py:113` 的 `direct_transformers_import(...)` 直连模块对象——回填惰性
   顶层模块碰不到它。

## 3. 修复

`parts/qwen3vl/te.py:build_processor` 内局部子类 `_Processor(Qwen3VLProcessor)`，只覆写
`check_argument_for_proper_class`：`video_processor` 一项**仅在解析失败**（AttributeError/
ValueError）时跳过检查；解析得通的环境照常检查，真正的类型错配（TypeError）照抛。
构造件与旧版逐一对应（image_processor / tokenizer / video_processor 三件、同库类），
引擎图像路径不用 video_processor，数值路径零改动。不回填、不 monkeypatch 库全局、不加依赖。

## 4. 验证

- **回归测试**（fast lane，CPU）：`tests/test_model_q21_units.py::test_build_processor_assembles_without_torchvision`
  —— 真 tokenizer 装配 processor，图像路产出齐且自洽：512² 输入 grid = (1,32,32)、
  图像 token 数 = grid.prod() // merge²、pixel_values 全有限。修复前该测试即复现 AttributeError。
- **GPU 两腿**（2026-12-07，24G 卡，显存窗口 `reports/gpu_window_q21fix.json` PASS rc=0，
  Strata 恢复 gate=ok；512×512 / 8 步 / seed 0）：

  | 腿 | 结果 | 墙钟 | PNG SHA256 | 画面 |
  |---|---|---|---|---|
  | t2i（"a red cube on a white table"） | succeeded | 29.4 s | `208B50F9…460EE17` | 红 cube 白桌，nan/inf=0、flat=false |
  | 参考图（ref=`reports/samples/M5_a4_semantic_blue_cube.png`，ref_resolution 1024） | succeeded | 30.9 s（condition 7.3 s） | `DAF5D576…49496EEE` | 蓝 cube 身份保持 |

  两腿 `dit_load_mode`/`te_load_mode` 均 `resident/resident`（干净卡自动判定，块级流式不触发）。
- **fast lane**：785 passed, 1 skipped。

## 5. 口径附注

- 窗口脏线被 nvidia-smi 峰值（23571 MiB > 20000）踩到——那是引擎自身分配经 nvidia-smi 的读数
  （Windows 虚高，AGENTS.md 只作附注）；开窗门禁按 `mem_get_info`（22637 MiB free）过。
  功能证据有效；**步时不当干净卡性能数字引用**。
- 对参照 A 的逐位对账重建（`images/ref-edit-parity.md` §5 的 m5_a4 两腿 harness，引用旧模块路径）
  未做：transformers 版本自 12 月对账后已变，逐位基线需单独标定，不与本修复混账。