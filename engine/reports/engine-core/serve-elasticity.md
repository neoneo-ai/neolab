# serve 弹性（闲置让卡）端到端验收 —— 2026-12-16

## 目的

`neolab serve` 常驻会话在闲置时把显存让出去（FreeVideo §4 同形，plan §4.7 落点），
且旋钮全走参数（`--yield on|off` / `--yield-idle-s` / `--yield-other-mib` / `--yield-poll-s`）。
本验收用**真机真发图**跑通「出图 → 闲置让卡 → 再出图」整条链，并对照 `--yield off`。

机器：RTX 5090 级单卡（`torch.cuda.mem_get_info` 实测 24427 MiB 总 / 开跑前 21807 MiB 空）。
解释器：仓库根 `.venv`；服务经 `neolab serve`（console script）。

## 实测

### 1. 参数面与拒绝路径（`neolab serve --help` 全英文）

| 命令 | 结果 |
| --- | --- |
| `serve --port 8799`（缺省） | `yield_watch=on` |
| `serve --port 8800 --yield off` | `yield_watch=off` |
| `serve --port 8801 --yield-idle-s 60 --yield-other-mib 1024 --yield-poll-s 2` | `yield_watch=on` |
| `serve --yield-idle-s=-1` | exit 2 · `yield_knob_invalid: idle_limit_s=-1.0 cannot be negative` |
| `serve --yield-poll-s 0.001` | exit 2 · `yield_knob_invalid: poll_s=0.001 is below 0.01` |
| `serve --yield maybe` | exit 2 · argparse `invalid choice: 'maybe' (choose from 'on', 'off')` |

非法旋钮 = **服务起不来**（退出码 2 + stderr 一行），不静默按缺省跑。

### 2. `health.yield_watch` 生效口径

| 服务 | `yield_watch` |
| --- | --- |
| 8799（缺省） | `{"idle_limit_s": 300.0, "other_growth_mib": 512.0, "poll_s": 1.0}` |
| 8800（`--yield off`） | `null` |
| 8801（自定义） | `{"idle_limit_s": 60.0, "other_growth_mib": 1024.0, "poll_s": 2.0}` |

参数给了什么，`health` 就回什么 —— 生效与否不必翻日志或环境变量。

### 3. 真发图 → 闲置让卡（8805：`--yield-idle-s 5 --yield-poll-s 0.5`）

请求：`z_image` / `quant=bf16` / 512x512 / `steps=4` / `seed=1`。

- 首发 **succeeded**，墙钟 26.6 s（含冷装载）；产物
  `reports/engine/e2e_yield_z_image_512x512_1.png`；
  会话驻留 `dit 12309817472 B` + `te 8044936192 B` + `vae 167639366 B`。
- 队列排空后 **让卡 fires**（`session.yield.last`）：
  `reason=idle` · `demoted={te: off/7672 MiB, dit: off/11739 MiB}` ·
  `freed_mib=11914` · `recovered=true` · `free_mib_after=22641` · `seconds=3.9`。
  让卡走的是梯度（`keep_role(off)` → `unload`），不是整卸。
- 随后 18 s 连打 `health`：`yield_count` 恒 1、`free` 恒 22641 MiB —— **不反复抖**
  （让完就停手，等下一发排空再取 baseline）。
- **让完之后仍能出图**：同服务再发一发（`seed=2`，512x512）→ **succeeded**，墙钟 53.9 s
  （冷装载回来，符合预期：让卡换的是「下次要重装」）。

### 4. 对照：`--yield off`（8800）

同一发请求 **succeeded**（23.5 s，产物 `e2e_off_z_image_512x512_2.png`），
之后 14 s 连打 `health`：`yield_count` 恒 **0**、`free` 恒 **10727 MiB**
（会话一直驻留、卡不还）—— 与 8805 的 22641 MiB 形成直接对照。

### 4b. 真出片（压力档；8806：`--yield-idle-s 8 --yield-poll-s 1`）

图像那一发的驻留只有 ~20 GiB 里的一小块，压力不够 —— 换 **minimax_h3 出片**重跑。

请求：`minimax_h3` / `quant=int8` / 480x256 / `frames=22` / `fps=24` / `steps=20` / `seed=3`。

- **succeeded**，墙钟 **27.4 s**；产物 `reports/engine/e2e_video_yield_minimax_h3_480x256x22_3.mp4`
  （48.1 KB；MP4 双轨 video+audio，`tkhd` 480x256，`stsz` sample_count **22**，
  `mdhd` 0.917 s = 22 帧 @ 24 fps）+ `..._latents.pt`。
- 装载落点：`dit = minimax_h3_fl2va_pruned_int8_convrot.safetensors`、
  `te = qwen3vl_32b_minimax_h3_int8_convrot.safetensors`、`video_vae`、`audio_vae`、`tae`、`upscaler`；
  驻留 `dit 20958051328 B` + `video_vae 2791818864 B` + `audio_vae 605128640 B`；
  `te_residency=off`、`dit_residency=cpu`（条件塔下宿主、DiT 留 CPU —— 卡上放不下全驻留，
  引擎按余量自己降档，不静默）。
- 队列排空后 **让卡 fires**（出片档比出图档更重，梯度释放看得更清）：
  `reason=idle` · `demoted={video_vae: off/2662 MiB, audio_vae: off/577 MiB, dit: off/19987 MiB}` ·
  `freed_mib=3380` · `recovered=true` · `free_mib_after=22641` · `seconds=4.6`。
  随后 18 s 连打 `health`：`count` 恒 1、`free` 恒 22641 MiB —— 不抖。
- **让完之后仍能出片**：同服务再发一发（`seed=4`）→ **succeeded**，墙钟 27.3 s，
  产物 `e2e_video_reload_minimax_h3_480x256x22_4.mp4`（44.5 KB）。

**出片档暴露的一条真实约束（值得记）**：让卡**还的是显存，不还宿主内存**。
第一发让卡之后立刻再发一发，撞上
`host_ram_insufficient`：`dit pageable 常驻需 ~19998 MiB，当前仅 13346 MiB 可用`
（总 95858 / 底线 4792）—— 卡是空的（22641 MiB free），挡路的是**宿主 RAM**。
等宿主内存回落到 37 GiB 后同一发 **succeeded**（27.3 s）。
这是 D4 硬底的正确形态（不静默 OOM、显式失败带读数），但说明：
**与 LLM 引擎同机时，让卡不等于「随时能重装」** —— 重装载的门槛在宿主内存上。

另一条（未解，记档）：给 `models` 显式指 `fasth3_omniref_8step_pruned_int8_convrot.safetensors`
+ `qwen3vl_32b_minimax_h3_int4_convrot.safetensors` 时，作业在 `load` 段失败于
`KeyError: '__metadata__'`（`code=internal`，2.1 s）—— 缺省解析路径不撞这条，
显式指这两个件才撞。留作待查（不影响本轮验收：验收走缺省解析）。

### 5. `neolab knobs`（旋钮统一查看口）

`--set-only` 回当前真设的项；`unregistered_env` 把目录没登记的项列出来：
设 `NEO_BRAND_NEW_KNOB=1` 与遗留的 `NEO_YIELD_IDLE_S=42` 后，两者都被列出
（`unregistered_env: ["NEO_BRAND_NEW_KNOB", "NEO_YIELD_IDLE_S"]`）——
遗留 env 不再悄悄生效，而是被点名。

## 结论

- 参数面（`--yield on|off` + 三枚 `--yield-*`）端到端可用：缺省开、显式关、非法值退出码 2。
- 让卡真实发生且**可测量**：`idle` 触发、梯度释放、平台/封顶实测 `recovered`，账在 `session.yield`。
- 让卡之后可恢复出图与**出片**（冷装载），代价记在墙钟上，不假装无损。
- `--yield off` 下完全不评估 —— 独占机器时的正确形态。
- **出片档（minimax_h3 / 20 步 / 22 帧）是有效压力档**：驻留 dit 20.96 GiB + 两路 VAE，
  让卡梯度释放看得比出图档清楚（`dit off/19987 MiB` + 两路 VAE）。
- **让卡还显存、不还宿主内存**：重装载的门槛在宿主 RAM（`host_ram_insufficient` 实测），
  与 LLM 引擎同机时「让了卡」不等于「随时能重装」。
- 引擎 fast lane 同轮 **1112 passed**（`tests/test_yield.py` 22 + `tests/test_knobs.py` 11）。

## 未覆盖

- `other_program_gpu` 与 `ram_low`（原 `host_memory_low`）两条判据只到 Tier A（假读数），未做真机双进程对照。

## 命名收口（2026-12-16）：轴名一律 `vram` / `ram`

让卡账与判据的轴名此前混用三套词（`freed_mib` / `host_freed_mib` / 「宿主内存」），
实测里最容易看错 —— 同机争用卡在**内存**上，而旧账只记显存轴，会把一次
「显存只还 8 MiB、内存还了 26.5 GiB」的让卡看成空操作。收口为：

| 轴 | 字段 | 判据 |
| --- | --- | --- |
| 显存 | `vram_freed_mib` / `vram_free_mib_after` / `vram_recovered` | `other_program_gpu` |
| 内存 | `ram_freed_mib` / `ram_free_mib_after` / `ram_recovered` | `ram_low`（原 `host_memory_low`） |

`yield_trigger` 参数同步改名（`ram_available_mib` / `ram_floor_mib`），
`yield_release` 注入点改名（`vram_reader` / `ram_reader`）。
本文档上文引用的旧字段名（`freed_mib` / `free_mib_after` / `recovered`）是**当时的实测原样**，
不改写历史证据；此后新增证据一律用新名。
- 与 LLM 引擎同机的**入向**协调（Studio 宿主 `llm_window` 的 `beforeRestore` 钩子）尚未接线。