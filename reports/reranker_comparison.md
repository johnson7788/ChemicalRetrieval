> ⚠️ DEPRECATED (v1): training candidate pools included validation/test entities. Use reranker_comparison_v2.md.

# Triplet vs Listwise reranking（固定 Top-20 指纹候选池）

候选池：每个查询取 Morgan/Tanimoto Top-20（排除自身）；24 个有同骨架相关项的查询，其中训练 18、val 3、test 3。相关性仍为同一 Bemis-Murcko 骨架。

| 方法 | split | Top-1 | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| before | val | 1.000 | 0.218 | 0.786 | 0.857 | 1.000 |
| before | test | 1.000 | 0.135 | 0.563 | 0.742 | 1.000 |
| before | all | 0.958 | 0.153 | 0.583 | 0.754 | 0.964 |
| triplet | val | 1.000 | 0.218 | 0.702 | 0.905 | 1.000 |
| triplet | test | 1.000 | 0.135 | 0.462 | 0.720 | 1.000 |
| triplet | all | 1.000 | 0.156 | 0.591 | 0.839 | 1.000 |
| listwise | val | 1.000 | 0.218 | 0.786 | 0.905 | 1.000 |
| listwise | test | 0.889 | 0.126 | 0.554 | 0.729 | 0.944 |
| listwise | all | 0.986 | 0.155 | 0.610 | 0.819 | 0.993 |

## 混淆类型（all 24，跨 seed 均值）

| 类型 | n | before Top-1 | triplet Top-1 | listwise Top-1 | before R@5 | triplet R@5 | listwise R@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| same_scaffold_different_substituent | 21 | 1.000 | 1.000 | 0.984 | 0.599 | 0.588 | 0.613 |
| constitutional_isomer | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 1.000 |
| high_similarity_different_scaffold | 1 | 0.000 | 1.000 | 1.000 | 0.000 | 0.417 | 0.333 |
| image_confusable_proxy | 5 | 1.000 | 1.000 | 1.000 | 0.363 | 0.363 | 0.363 |
| ordinary | 13 | 1.000 | 1.000 | 0.974 | 0.553 | 0.573 | 0.576 |

普通样本（`ordinary`）在 before 的 Top-1/R@5 见上表最后一行；若优化后数值下降，就是普通样本退化。held-out 分组样本更小，完整数字见 JSON 的 `category_metrics_heldout`。

所有数字受 28 实体、Top-20 候选池与 val/test 各 3 的样本量限制；它验证了两种损失的实现与对比，不足以得出统计显著结论。
