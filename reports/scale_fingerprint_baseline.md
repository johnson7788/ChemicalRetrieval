# 100k Morgan/Tanimoto 规模基线

候选：全部 100,000 结构（排除自身）；相关性=同 Bemis-Murcko 骨架。只有存在同骨架候选的查询纳入。
100k 中 same-scaffold 正例非常不平衡（entity-test 平均数千相关），因此用 Hit@k / MRR@10 作标题，micro Recall@10 同时给出。

| 范围 | eligible queries | Hit@1 | Hit@5 | Hit@10 | MRR@10 | micro Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| entity_level | 8754 | 0.7972 | 0.9321 | 0.9533 | 0.8560 | 0.000863 |
| scaffold_level | 7944 | 0.7249 | 0.9153 | 0.9456 | 0.8059 | 0.012692 |

Bootstrap 95% CI 完整字段见 JSON。
