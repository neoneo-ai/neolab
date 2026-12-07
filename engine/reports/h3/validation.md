# M7 视频引擎验证判定表

| 报告 | 家族 | 输入 | 输出 | 帧 | 步 | 装载 | 锚点 | s/步 | 条件 s | 峰值 MiB | 判定 | 出片 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M7_g5_anchor.json | minimax_h3 | 480x256 | 480x256 | 22 | 8 | int8 | first | 4.52 | 0.078 | 6626 | PASS | M7_g5_anchor_0_minimax_h3_480x256x22_0.mp4 |
| M7_g5_fl2v.json | minimax_h3 | 480x256 | 480x256 | 22 | 8 | int8 | fl2v | 6.251 | 0.086 | 6649 | PASS | M7_g5_fl2v_0_minimax_h3_480x256x22_0.mp4 |
| M7_g5_t2va.json | minimax_h3 | 480x256 | 480x256 | 22 | 8 | int8 | - | 8.346 | 0.078 | 6602 | PASS | M7_g5_t2va_0_minimax_h3_480x256x22_0.mp4 |
| M7_g5_tae_upscale.json | minimax_h3 | 480x256 | 960x512 | 22 | 8 | int8+tae+up2 | first | 7.775 | 0.12 | 6626 | PASS | M7_g5_tae_upscale_0_minimax_h3_480x256x22_0.mp4 |

**总判定：PASS**（4 条冒烟；非平坦/非静止/非静音、换 prompt 画面变、逐位复现、首步双前向逐位同、锚点增益）
