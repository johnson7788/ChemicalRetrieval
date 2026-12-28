# 逐项消融实验（统一多模态模型）

同一图预训练权重、seed=42、500 epoch；移除一个组件，其余保持不变。

| 变体 | test 宏平均 R@1 | test 宏平均 R@5 | test 宏平均 R@10 | ΔR@1 vs full | test struct→image R@1 | test image→struct R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 0.000 | 0.667 | 0.833 | +0.000 | 0.000 | 0.000 |
| without_shared_trunk | 0.000 | 0.778 | 0.833 | +0.000 | 0.000 | 0.000 |
| without_local_constraints | 0.056 | 0.611 | 0.667 | +0.056 | 0.000 | 0.000 |
| without_reaction_alignment | 0.000 | 0.611 | 0.722 | +0.000 | 0.000 | 0.000 |
| without_hard_negatives | 0.111 | 0.500 | 0.722 | +0.111 | 0.333 | 0.000 |

宏平均 = 六个方向的等权平均（structure↔image、structure↔description、structure↔name），test 仅 3 个实体。
完整方向级指标在 JSON 的 `variants.*.test.directions`；local constraints 的移除与 `without_local_constraints` 对应。
反应对齐是辅助 loss（共享图编码器上的反应物+条件→产物 InfoNCE），只由 full 等启用；困难负例 margin 仅用于跨模态实体匹配，不用于 same-scaffold 相关性标签。
