# Triplet vs Listwise 重排（v2，协议隔离）

v1 的候选池包含了全部验证/测试实体，已废弃；v2 区分三种留出协议。

| 协议 | test 查询 | before Top-1 | before R@5 | triplet Top-1/R@5 | listwise Top-1/R@5 |
| --- | ---: | ---: | ---: | ---:| ---: |
| query_level_leave_out | 3 | 1.000 | 0.563 | 1.000/0.462 | 0.889/0.554 |
| entity_level_holdout | 3 | 1.000 | 0.563 | 0.667/0.341 | 0.667/0.443 |
| scaffold_level_holdout | 4 | 1.000 | 1.000 | 0.333/0.583 | 0.000/0.000 |

完整 val/test 指标与每 seed 明细见 `reports/reranker_comparison_v2.json`。
entity-level 与 scaffold-level 才可用于声称新分子/新骨架留出；query-level 只允许用于查询留出。
所有结果仍是 3–5 条查询的小样本。
