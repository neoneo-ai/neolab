# 人眼复核产物（2026-11-27）

数值判据在 `reports/engine-core/validation.md` / `reports/h3/validation.md`；这份索引是配套的**可看产物**，
用来确认"MiB 数对了、判据布尔为真"之外，画面与运动是否合理。

**先看这一张**：`reports/samples/REVIEW_sheet.png`（30 格 = 12 张静帧 + 6 条视频的首/中/尾帧，
每格左上角是来源文件名）。再按需逐条打开下面的 mp4。

## 出图（M6 口径，4 条全 PASS）

| 产物 | 配置 | 数值 | 该看什么 |
|---|---|---|---|
| `REVIEW_q21_t2i_0/1_*.png` | qwen21 int8 512x512 20 步 | 换 prompt 画面差 74.81，0.085s/步 | 人像/吉他两图的质感、手指与弦、背景透视 |
| `REVIEW_krea2_t2i_0/1_*.png` | krea2 int8 576x576 8 步 | 换 prompt 画面差 90.17，0.234s/步 | 同上的构图与皮肤/布料高频 |
| `REVIEW_q21_ti2i_0_*.png` | qwen21 512x512 10 步 + 2 张参考（`ref_style_a/b`） | 带参考 vs 无参考差 29.22 | 参考的风格/色调有没有进画面（`_noref` 是同 prompt 的对照） |
| `REVIEW_krea2_ti2i_0_*.png` | krea2 576x576 8 步 + 2 张参考 | 带参考 vs 无参考差 118.38 | 参考对构图的影响比 q21 更强，看是否过强 |

## 出片（minimax_h3 fl2va int8，480x256 / 22 帧 / 8 步 / 含音轨）

| 产物 | 配置 | 数值 | 该看什么 |
|---|---|---|---|
| `REVIEW_h3_t2v_0_*.mp4` | 纯文生视频 | motion 1.000，音轨 rms 0.0099 | 运动是否连贯（不是逐帧闪烁）、有无形变崩坏、音画是否都在动 |
| `REVIEW_h3_i2v_*.mp4` | 首帧锚点 = `ref_style_a.png` | 首帧与锚点差 5.15 | 开场是否就是那张图；后段是否自然接续 |
| `REVIEW_h3_fl2v_*.mp4` | 首 = `a.png`，尾 = `b.png` | 首帧差 120.98 / 末帧差 6.91 | **首帧没咬住锚点**（见下方发现 2），末帧咬住了 |
| `REVIEW_h3_fl2v_harnesscfg_*.mp4` | 首 = `b.png`，尾 = `a.png`（M7 原配置） | 首帧差 7.70 / 末帧差 5.74 | 同一条 fl2v 通路两端都咬住的样子，作为对照 |
| `REVIEW_h3_tae2x_*.mp4` | 首帧锚点 + TAE 预览 + latent 2x 上采样 | 960x512，**7 帧**，motion 1.000 | 上采样后的清晰度；帧数为什么是 7 见发现 3 |

## 本次附带发现

1. **参考图通道数（已修）**：`image_tensor` 只在源图不是 RGB/RGBA 时才补 alpha，而 2.1 的 VAE
   `conv_in` 是 4 通道。引擎自己的 PNG 输出是 RGBA，所以这个洞只在**外部参考图**（普通 RGB PNG/JPG）
   上暴露——`data/ref_style_*.png` 一进 q21 的 TI2I 就 `expected input[1,3,H,W] to have 4 channels`。
   现在 `image_tensor(..., channels=4)` 默认按 2.1 口径收敛，krea2 的 q1 VAE 显式传 `channels=3`；
   单测 `test_image_tensor_channel_modes` 守住双向收敛。
2. **fl2v 首关键帧约束会随画面组合变弱**（未定性为缺陷，留给人眼判断）：同一条通路
   `首=b/尾=a` 两端都紧（7.70 / 5.74，与 `M7_g5_fl2v.json` 记录的 7.55 / 5.80 一致），
   换成 `首=a/尾=b` 首帧就漂到 120.98（`prompt#0` 也是 87.91）。末帧两种组合都咬住（5.7~8.5），
   单独给 `a` 当首帧（i2v）也咬住（5.15）。即：**首关键帧的约束不是无条件成立的**，
   权重行为而非代码路径（同代码复现出 7.7/5.7）。看 `REVIEW_h3_fl2v*.mp4` 对比即可判断。
3. **TAE 预览腿输出 7 帧**（既有行为，非本次引入）：`M7_g5_tae_upscale_*.mp4` 也是 7 帧 960x512。
   `decode_meta.latent_frames=7`，TAE 预览链路 1 潜帧出 1 帧，不做时间上采样；VAE 链路才展开到 22 帧。

## 复现

```powershell
# 静帧（M6 harness，自带判据与 sidecar）
python scripts/harness/m6_engine_smoke.py --family=qwen21 --size=512x512 --steps=20 --seed=0 --attn=segmented --out=REVIEW_q21_t2i --limit=2
python scripts/harness/m6_engine_smoke.py --family=krea2 --size=576x576 --steps=8 --seed=0 --out=REVIEW_krea2_t2i --limit=2
python scripts/harness/m6_engine_smoke.py --family=qwen21 --size=512x512 --steps=10 --seed=0 --attn=segmented --out=REVIEW_q21_ti2i --limit=1 --ref-resolution=512 --ref=data/ref_style_a.png,data/ref_style_b.png
python scripts/harness/m6_engine_smoke.py --family=krea2 --size=576x576 --steps=8 --seed=0 --out=REVIEW_krea2_ti2i --limit=1 --ref-resolution=512 --ref=data/ref_style_a.png,data/ref_style_b.png

# 视频（每条只生成一次，不留复现腿）+ 对照图
python scripts/spike/review_media.py --videos=1
python scripts/spike/review_media.py --sheet=1
```
