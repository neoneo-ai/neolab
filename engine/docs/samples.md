> **中文**（本文，主档）· **English**: [samples.en.md](samples.en.md)

# 真机样例与实测性能

> 二级文档：本文收**真机跑出来的产物**与**实测数字**，逐步补齐。
> 契约看 [`engine_api.md`](engine_api.md)，机制看各二级文档，验收证据看 [`reports/`](index.md)。

口径：**实测数字只来自本机实跑**（12 GB 显存卡，`torch.cuda.mem_get_info` 为闸），
不写推算值。跑一次落一条账（`<产物根>/timings.jsonl`），本文的数就是那张账的摘录。

## 样例

仓库内样例在 [`docs/assets/`](../README.md#generation-samples)（根 README 同一批）。
批量产物的完整落点是 `<数据根>/output/`，本文只把代表性几条收进仓库。

### 图像

| 样例 | 家族 / 模式 | 几何 · 步数 | 实测 |
| --- | --- | --- | --- |
| [文生狐](../../docs/assets/sample-t2i-krea2.png) | krea2 · t2i | 512×512 · 4 步 | 墙钟 **48.5 s**、平均 **1.72 s/步**、峰值 **8464 MiB**（job `4da5409c`） |
| [参考编辑](../../docs/assets/sample-ref-edit-qwen21.png) | qwen21 · 参考编辑 | 512×512 | 出图腿，能力位 `edit_multi_ref` |

### 视频

| 样例 | 家族 / 模式 | 几何 · 帧 · 步数 | 实测 |
| --- | --- | --- | --- |
| [雪原红狐（循环预览）](../../docs/assets/sample-video-minimax-h3.gif) · [mp4](../../docs/assets/sample-video-minimax-h3.mp4) | minimax_h3 · fl2va + pika LoRA | 1280×704 · 124 帧 · 20 步 | 墙钟 **2845.3 s**、平均 **131.75 s/步**、峰值 **11057 MiB**（job `aba7958a`） |
| [霓虹雨夜街](../../docs/assets/sample-batch-rainy-street.mp4) | minimax_h3 · t2va（批量第 2 发） | 832×480 · 73 帧 · 8 步 | 见下批量账（job `99a0d7f3`） |
| [落日屋顶蒸汽](../../docs/assets/sample-batch-rooftop-steam.mp4) | minimax_h3 · t2va（批量第 3 发） | 832×480 · 73 帧 · 8 步 | 同上 |
| [窗面霜花微距](../../docs/assets/sample-batch-frost-macro.mp4) | minimax_h3 · t2va（批量第 4 发） | 832×480 · 73 帧 · 8 步 | 同上 |
| [雪原红狐（批量·循环预览）](../../docs/assets/sample-batch-fox.gif) · [mp4](../../docs/assets/sample-batch-fox.mp4) | minimax_h3 · t2va（批量第 1 发） | 832×480 · 73 帧 · 8 步 | 同上 |

四条批量样例都带**非静音音轨**（双流家族必出音轨），每条约 **3.04 s**（73 帧 @24 fps）。
第 4 发另附引擎自动出的续接链成片 `sample-batch-pika8_4.chain.mp4`（1.36 MB，只收进产物根、未进仓库）。

### 动作与快速运动（Singularity 模型）

一批专测**快速运动**与**打斗**场面的样例，用 **Singularity** ref2va v3 int8 DiT +
pika LoRA（`models.lora` 角色位）、int8、832×480 · 73 帧 · 24 fps · 8 步、逐发独立种子。
整批 6 发一次提交（job `a7ba4dd2`），**6/6 succeeded**、整批墙钟 **488.6 s**（约 81 s/发）。
每条带非静音音轨；`motion` 是引擎逐发回的运动指标（越高动得越狠）。

| 样例 | 场面 | motion | 预览 |
| --- | --- | --- | --- |
| [道场对练](../../docs/assets/sample-action-dojo-spar.gif) · [mp4](../../docs/assets/sample-action-dojo-spar.mp4) | 打斗：昏暗道场里两人对练，拳脚快换，手持镜头跟随 | 0.655 | GIF 循环 |
| [雨夜屋顶剑斗](../../docs/assets/sample-action-sword-duel.gif) · [mp4](../../docs/assets/sample-action-sword-duel.mp4) | 打斗：雨夜屋顶剑斗，兵刃相击溅火星，快速格挡与突刺 | **0.960** | GIF 循环 |
| [起跑爆发](../../docs/assets/sample-action-sprinter.gif) · [mp4](../../docs/assets/sample-action-sprinter.mp4) | 快速运动：短跑运动员起跑爆发，低机位追踪，跑道运动模糊 | **0.979** | GIF 循环 |
| [压弯摩托](../../docs/assets/sample-action-motorcycle.mp4) | 快速运动：摩托高速压弯，低机位，背景拖影 | — | mp4 |
| [天台跑酷](../../docs/assets/sample-action-parkour.mp4) | 快速运动：跑酷手跨天台跃gap，追拍镜头 | — | mp4 |

六发 `video` 形状均 `[3,73,480,832]`、`nan=0`/`inf=0`、`flat=false`、`static=false`（无静帧无塌缩）；
每发均已落 continuation 记录（可喂 `continue_from` 续接）。第 6 发（同步街舞）另附引擎自动出的
续接链副本，但该发质量不达标（肢体与人数不稳），**撤出样例位**，产物留运行目录未归档。

**这批是宣传可用素材**：打斗与快速运动是扩散视频最容易塌的两类场面，这里六发全过、
motion 0.66–0.98，说明 Singularity ref2va 在高速运动下不塌。

**第二轮补样（长时长，agent 运行 `6fc9571d`）**：同参数补一条长的——

| 样例 | 场面 | 几何 | 预览 |
| --- | --- | --- | --- |
| [压弯摩托 · 长版](../../docs/assets/sample-action-motorcycle-long.gif) · [mp4](../../docs/assets/sample-action-motorcycle-long.mp4) | 摩托高速压弯，低机位，背景拖影（与第 4 发同场面，拉时长） | 832×480 · 124 帧 · 5.22 s | GIF 循环 |

单发 job `59e7e39d` succeeded；墙钟按产物时间戳 **192 s**（含冷装载与 agent 步）。
124 帧在 17n+5 网格上；长时长一致性过关——前 4 秒稳，末约 1 秒在极限倾角下有轻微几何
漂移（抽帧可见）。同轮重做的街舞批量（`1f0581ff`，两发候选）肢体与人数仍不稳，质量不达标，
**撤下不入样例**，job 账留下表。本轮未落引擎逐发 motion/peak（宿主跑完重启，内存账丢失）。

## 实测性能账

只列本机实跑、有完整账目的作业。`peak` 是 `torch.cuda.mem_get_info` 口径的峰值占用。

| 作业 | 类型 | 家族 | 几何 · 帧 · 步数 | 墙钟 | 平均步耗时 | 峰值 |
| --- | --- | --- | --- | --- | --- | --- |
| `4da5409c` | image | krea2 | 512×512 · — · 4 步 | **48.5 s** | 1.72 s | 8464 MiB |
| `aba7958a` | video | minimax_h3 | 1280×704 · 124 · 20 步 | **2845.3 s** | 131.75 s | 11057 MiB |
| `99a0d7f3` | batch_video（4 发） | minimax_h3 | 832×480 · 73 · 8 步 | **270.8 s** | — | 9794 MiB |
| `a7ba4dd2` | batch_video（6 发·动作） | minimax_h3 | 832×480 · 73 · 8 步 | **488.6 s**（约 81 s/发） | — | 作业未逐发回 peak；运行后遥存 10343/12282 MiB |
| `59e7e39d` | video（摩托长版） | minimax_h3 | 832×480 · 124 · 8 步 | **192 s**\* | — | 未落账 |
| `1f0581ff` | batch_video（2 发·舞蹈重做） | minimax_h3 | 832×480 · 73 · 8 步 | **253 s**\* | — | 未落账 |

\* 末两行墙钟按产物文件时间戳（含冷装载与 agent 步）；peak 未落账——引擎跑完后重启，内存账丢失。

读法与结论：

- **批量省的是装载，不是采样**。`99a0d7f3` 四发共 270.8 s（**约 67.7 s/发**），对比单发
  `aba7958a` 的 2845.3 s——但两者几何与步数不同，**不能直接相除**。批量路径 TE 一次编码全部、
  DiT 全程驻留、解码前只散一次、settle 一次（口径见 [`engine_api.md`](engine_api.md)「批量出片」）。
- **显存窗口是批量能跑起来的前提**。本机 12 GB 卡上本机 LLM 占着大半显存；批量要求 DiT 全程驻留，
  不腾显存必 OOM。走 studio 生成腿时 `llm_window=auto` 在作业前卸本机 LLM、终态后恢复
  （口径见 [`vram-window.md`](vram-window.md)）。直连引擎端口绕过这条腿时，就得自己开
  `scripts/harness/gpu_window.py`。
- **单发 1280×704×124 · 20 步的峰值 11057 MiB 已贴近 12 GB 卡上限**；同几何上批量会超
  （实测预算预测 17921 MiB vs 可用 11053，超 6868 → 引擎子进程退出）。480p 是这张卡上批量的合理档。
- **步数不是越多越好**。8 步配 LoRA 与 20 步出厂档在样例观感上差距有限，而墙钟差数倍；
  蒸馏 adapter 只收 2/4 步（口径见 [`distill.md`](distill.md)）。

## 怎么复现

```powershell
# 图像（仓库根 .venv，引擎可编辑安装）
.venv\Scripts\python -m neolab.core image --family=krea2 --quant=int8 `
  --prompt "<提示词>" --size 512x512 --steps 4 --brief

# 视频单发（1280×704·124 帧·20 步；12 GB 卡上这是峰值上限档）
.venv\Scripts\python -m neolab.core video --model dit=minimax_h3_fl2va_pruned_int8_convrot.safetensors `
  --prompt "<提示词>" --width 1280 --height 704 --frames 124 --fps 24 --steps 20

# 视频批量（480p·8 步；批量走 studio 生成腿才会开显存窗口）
# 契约字段见 engine_api.md「批量出片」；LoRA 走 models.lora 角色位，不走 lora 数组
# （lora 数组走 catalog 查表，pika 不在表里会 model_not_found）。
```

> 批量与「显存窗口」的联动在 studio 侧：agent 生成腿提交前开窗口、终态收账。
> 引擎侧单独跑 GPU 任务时先开 `scripts/harness/gpu_window.py`，跑完必恢复。

## 待补

- 出片各模式（fl2va / ref2va / t2va）的同几何对照账。
- 蒸馏 adapter（pi-H3 2/4 步）与 VDN-H3 的实测对照。
- 注意力后端（flex / sage / sol）的同机对照。
- 图像家族（krea2 / qwen21 / z_image / moss）的批量账。