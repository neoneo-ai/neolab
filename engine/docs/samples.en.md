> **English** (this document) · **中文**: [samples.md](samples.md)

> **Mirror convention**: this file is the English mirror of [`samples.md`](samples.md)
> (Chinese, the source of truth). When the Chinese document changes, update this mirror in the
> same commit.

# Real-machine samples and measured performance

> Secondary document: this file collects **artifacts produced on real machines** and **measured numbers**, filled in incrementally.
> Contract: [`engine_api.en.md`](engine_api.en.md); mechanisms: the second-level documents; acceptance evidence: [`reports/`](index.en.md).

Convention: **measured numbers come only from real runs on this machine** (12 GB VRAM card, gated by `torch.cuda.mem_get_info`);
no computed values. Each run drops one ledger entry (`<artifact root>/timings.jsonl`); the numbers in this file are excerpts of that ledger.

## Samples

In-repo samples live in [`docs/assets/`](../README.en.md#generation-samples) (the same batch as the root README).
The full landing spot for batch artifacts is `<data root>/output/`; this file only collects a few representative ones into the repo.

### Image

| Sample | Family / mode | Geometry · steps | Measured |
| --- | --- | --- | --- |
| [Text-to-image fox](../../docs/assets/sample-t2i-krea2.png) | krea2 · t2i | 512×512 · 4 steps | Wall clock **48.5 s**, mean **1.72 s/step**, peak **8464 MiB** (job `4da5409c`) |
| [Reference edit](../../docs/assets/sample-ref-edit-qwen21.png) | qwen21 · reference edit | 512×512 | Image leg, capability bit `edit_multi_ref` |

### Video

| Sample | Family / mode | Geometry · frames · steps | Measured |
| --- | --- | --- | --- |
| [Red fox on snowfield (looping preview)](../../docs/assets/sample-video-minimax-h3.gif) · [mp4](../../docs/assets/sample-video-minimax-h3.mp4) | minimax_h3 · fl2va + pika LoRA | 1280×704 · 124 frames · 20 steps | Wall clock **2845.3 s**, mean **131.75 s/step**, peak **11057 MiB** (job `aba7958a`) |
| [Neon rainy-night street](../../docs/assets/sample-batch-rainy-street.mp4) | minimax_h3 · t2va (batch shot 2) | 832×480 · 73 frames · 8 steps | See the batch ledger below (job `99a0d7f3`) |
| [Sunset rooftop steam](../../docs/assets/sample-batch-rooftop-steam.mp4) | minimax_h3 · t2va (batch shot 3) | 832×480 · 73 frames · 8 steps | Same as above |
| [Window frost macro](../../docs/assets/sample-batch-frost-macro.mp4) | minimax_h3 · t2va (batch shot 4) | 832×480 · 73 frames · 8 steps | Same as above |
| [Red fox on snowfield (batch · looping preview)](../../docs/assets/sample-batch-fox.gif) · [mp4](../../docs/assets/sample-batch-fox.mp4) | minimax_h3 · t2va (batch shot 1) | 832×480 · 73 frames · 8 steps | Same as above |

All four batch samples carry a **non-silent audio track** (dual-stream families always produce audio), each about **3.04 s**
(73 frames @ 24 fps). The fourth shot additionally comes with the engine's automatic continuation-chain finished video
`sample-batch-pika8_4.chain.mp4` (1.36 MB, collected only into the artifact root, not into the repo).

### Action and fast motion (Singularity model)

A batch of samples testing **fast motion** and **fighting** scenes specifically, using the **Singularity** ref2va v3 int8 DiT +
pika LoRA (`models.lora` role slot), int8, 832×480 · 73 frames · 24 fps · 8 steps, an independent seed per shot.
The whole batch was submitted in one go (job `a7ba4dd2`), **6/6 succeeded**, total wall clock **488.6 s** (about 81 s/shot).
Each carries a non-silent audio track; `motion` is the engine's per-shot motion metric (higher = more motion).

| Sample | Scene | motion | Preview |
| --- | --- | --- | --- |
| [Dojo sparring](../../docs/assets/sample-action-dojo-spar.gif) · [mp4](../../docs/assets/sample-action-dojo-spar.mp4) | Fighting: two people sparring in a dim dojo, fists and kicks exchanged quickly, handheld camera follow | 0.655 | GIF loop |
| [Rainy-night rooftop sword duel](../../docs/assets/sample-action-sword-duel.gif) · [mp4](../../docs/assets/sample-action-sword-duel.mp4) | Fighting: sword duel on a rooftop on a rainy night, blades clashing and throwing sparks, fast parries and thrusts | **0.960** | GIF loop |
| [Sprint start burst](../../docs/assets/sample-action-sprinter.gif) · [mp4](../../docs/assets/sample-action-sprinter.mp4) | Fast motion: sprinter's explosive start, low-angle tracking, motion blur on the track | **0.979** | GIF loop |
| [Leaning motorcycle](../../docs/assets/sample-action-motorcycle.mp4) | Fast motion: motorcycle leaning hard through a high-speed bend, low angle, background streaked | — | mp4 |
| [Rooftop parkour](../../docs/assets/sample-action-parkour.mp4) | Fast motion: parkour runner leaping gaps across rooftops, chase-shot camera | — | mp4 |

All six `video` shapes are `[3,73,480,832]`, `nan=0`/`inf=0`, `flat=false`, `static=false` (no static frames, no collapse);
every shot landed a continuation record (feedable to `continue_from`). The sixth shot (synchronized street dance) additionally
comes with an engine-generated continuation-chain copy, but its quality missed the bar (limbs and figure count unstable) and it
was **withdrawn from the sample slot**; its artifacts stayed in the run directory, unarchived.

**This batch is promotion-usable material**: fighting and fast motion are the two scene types diffusion video collapses on most easily;
all six passing here, with motion 0.66–0.98, shows that Singularity ref2va does not collapse under high-speed motion.

**Second-round supplement (long cut, agent run `6fc9571d`)**: same parameters, one more, longer —

| Sample | Scene | Geometry | Preview |
| --- | --- | --- | --- |
| [Leaning motorcycle · long cut](../../docs/assets/sample-action-motorcycle-long.gif) · [mp4](../../docs/assets/sample-action-motorcycle-long.mp4) | Motorcycle leaning hard at speed, low angle, background streaked (same scene as shot 4, longer) | 832×480 · 124 frames · 5.22 s | GIF loop |

Single job `59e7e39d` succeeded; wall clock by artifact timestamps **192 s** (including cold load and agent steps).
124 frames sits on the 17n+5 grid; the longer-duration check passes — the first four seconds hold, the last ~1 s shows
slight geometric drift under the extreme lean (visible in extracted frames). The same-round dance redo batch (`1f0581ff`,
two candidates) still had unstable limbs and figure count, missed the quality bar, and was **withdrawn, not entering the
samples**; its job ledger stays in the table below. This round did not record the engine's per-shot motion/peak
(the host restarted after the run and the in-memory ledger was lost).

## Measured performance ledger

Only jobs run on this machine with complete ledgers. `peak` is peak occupancy under the `torch.cuda.mem_get_info` convention.

| Job | Type | Family | Geometry · frames · steps | Wall clock | Mean step time | Peak |
| --- | --- | --- | --- | --- | --- | --- |
| `4da5409c` | image | krea2 | 512×512 · — · 4 steps | **48.5 s** | 1.72 s | 8464 MiB |
| `aba7958a` | video | minimax_h3 | 1280×704 · 124 · 20 steps | **2845.3 s** | 131.75 s | 11057 MiB |
| `99a0d7f3` | batch_video (4 shots) | minimax_h3 | 832×480 · 73 · 8 steps | **270.8 s** | — | 9794 MiB |
| `a7ba4dd2` | batch_video (6 shots · action) | minimax_h3 | 832×480 · 73 · 8 steps | **488.6 s** (~81 s/shot) | — | Job did not report per-shot peak; post-run telemetry 10343/12282 MiB |
| `59e7e39d` | video (motorcycle long cut) | minimax_h3 | 832×480 · 124 · 8 steps | **192 s**\* | — | Not recorded |
| `1f0581ff` | batch_video (2 shots · dance redo) | minimax_h3 | 832×480 · 73 · 8 steps | **253 s**\* | — | Not recorded |

\* Wall clock for the last two rows is by artifact file timestamps (including cold load and agent steps); peak not recorded — the engine restarted after the run and the in-memory ledger was lost.

Reading and conclusions:

- **What the batch saves is loading, not sampling**. `99a0d7f3` took 270.8 s for four shots (**~67.7 s/shot**), versus 2845.3 s for the
  single shot `aba7958a` — but the two differ in geometry and step count, so they **cannot be divided directly**. The batch path encodes the
  TE once for all, keeps the DiT resident throughout, drops it only once before decoding, and settles once (convention in
  [`engine_api.en.md`](engine_api.en.md) "Batch video output").
- **The VRAM window is the prerequisite for the batch to run at all**. On this machine's 12 GB card, the local LLM holds most of the VRAM;
  the batch requires the DiT resident throughout, so without freeing VRAM it must OOM. Going through the studio generation leg,
  `llm_window=auto` unloads the local LLM before the job and restores it at terminal state (convention in
  [`vram-window.en.md`](vram-window.en.md)). When hitting the engine port directly and bypassing that leg, you must open
  `scripts/harness/gpu_window.py` yourself.
- **The single shot at 1280×704×124 · 20 steps peaks at 11057 MiB, already close to the 12 GB card's ceiling**; the same geometry in batch
  would exceed it (measured budget prediction 17921 MiB vs 11053 available, over by 6868 → the engine subprocess exits). 480p is the sane
  batch tier on this card.
- **More steps is not better**. 8 steps with a LoRA and the 20-step factory tier differ only modestly in sample appearance, while the wall
  clock differs several times over; the distillation adapter only takes 2/4 steps (convention in [`distill.en.md`](distill.en.md)).

## How to reproduce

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

> The batch ↔ "VRAM window" linkage lives on the studio side: the agent generation leg opens the window before submitting and closes the
> ledger at terminal state.
> When running GPU tasks on the engine side alone, open `scripts/harness/gpu_window.py` first and always restore afterwards.

## To be filled in

- Same-geometry comparison ledger for the video output modes (fl2va / ref2va / t2va).
- Measured comparison of the distillation adapter (pi-H3 2/4 steps) and VDN-H3.
- Same-machine comparison of attention backends (flex / sage / sol).
- Batch ledger for the image families (krea2 / qwen21 / z_image / moss).