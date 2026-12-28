# 100k GINE 掩码预训练（scale graph validation）

epochs=20, batch=512, seeds=[42, 43, 44]; 每 scope 只用其 split train，GINE 从零训练。

| scope | seed | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| entity_level | 42 | 0.677 | 0.775 | 0.809 | 0.719 |
| entity_level | 43 | 0.689 | 0.786 | 0.817 | 0.731 |
| entity_level | 44 | 0.690 | 0.790 | 0.822 | 0.733 |
| scaffold_level | 42 | 0.546 | 0.695 | 0.743 | 0.608 |
| scaffold_level | 43 | 0.569 | 0.708 | 0.760 | 0.628 |
| scaffold_level | 44 | 0.567 | 0.717 | 0.764 | 0.631 |

指纹基线（同 eligible 查询）见 reports/scale_fingerprint_baseline.json。
