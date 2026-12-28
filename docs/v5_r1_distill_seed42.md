# V5-1 关系蒸馏 seed42 结果（负）

报告：`reports/v5_r1_distill_seed42.json`；预注册 `reports/v5_r1_distill_prereg.json`。

设置：V4 B3 finetune 结构+图像初始，B2 name/deid text 初始；V4 train 3 epoch，batch512；
`L = InfoNCE(image)+InfoNCE(name)+multipos InfoNCE(deid)+λ KD`，KD 是 batch 内 z0 cosine
top20（τ=.05）教师分布到 student 的 KL；λ ∈ {0（对照）, .5, 1.0}，最多2次权重扫描。

| λ | guard Hit@1 | macro Hit@1 | macro差 vs λ0 | 最大方向下降 |
| ---: | ---: | ---: | ---: | ---: |
| 0（对照） | .6748 | .0647 | — | — |
| .5 | .7443 | .0534 | −.0113 | .0429 |
| 1.0 | .7660 | .0448 | −.0199 | .0636 |

- guard 单调上升但没有接近 .867679；macro 与图像方向明显下降；
- seed42 筛查**失败**（guard、macro、方向退化均不过）；
- V5-2 不启动，不补 43/44，不进入 C4；按 V5-3 停止分支。
