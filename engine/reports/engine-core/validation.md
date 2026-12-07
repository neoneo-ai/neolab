# M6 引擎验证判定表

| 报告 | 家族 | 尺寸 | 步 | 参考 | s/步 | 条件 s | 峰值 MiB | 判定 | 出图 |
|---|---|---|---|---|---|---|---|---|---|
| M6_smoke_krea2_256.json | krea2 | 256x256 | 4 | 0 | 0.159 | 1.351 | 22873 | PASS | M6_smoke_krea2_256_0_krea2_256x256_0.png |
| M6_smoke_krea2_576.json | krea2 | 576x576 | 8 | 0 | 0.252 | 1.065 | 22873 | PASS | M6_smoke_0_krea2_576x576_0.png |
| M6_smoke_krea2_refs2.json | krea2 | 576x576 | 8 | 2 | 1.808 | 8.231 | 29410 | PASS | M6_smoke_krea2_refs2_0_krea2_576x576_0.png |
| M6_smoke_q21_1step.json | qwen21 | 512x512 | 1 | 0 | 0.826 | 1.785 | 31468 | PASS | M6_smoke_q21_1step_0_qwen21_512x512_0.png |
| M6_smoke_q21_256.json | qwen21 | 256x256 | 4 | 0 | 0.402 | 1.755 | 31468 | PASS | M6_smoke_q21_256_0_qwen21_256x256_0.png |
| M6_smoke_q21_512.json | qwen21 | 512x512 | 25 | 0 | 0.082 | 1.609 | 31473 | PASS | M6_smoke_0_qwen21_512x512_0.png |
| M6_smoke_q21_refs.json | qwen21 | 256x256 | 8 | 2 | 0.724 | 4.906 | 31468 | PASS | M6_smoke_q21_refs_0_qwen21_256x256_0.png |

**总判定：PASS**（7 条冒烟，逐位复现/逐位首步/非黑图/提示词差异/参考生效）
