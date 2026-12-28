# 冻结模型评测（留出测试集 + 未见骨架）

- entity test：3 个留出实体；scaffold test：4 个未见骨架 query。
- 全部 eval/no_grad；checkpoint SHA-256 前后一致。
- 统一模型：whole_molecule_only（entity split / scaffold-holdout split）。
- 图/指纹/OCSR baseline 的覆盖范围见 JSON notes；“—” 表示该基线没有这种跨模态方向。

## entity_test

| 方法/方向 | R@1 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| fingerprint · structure→structure | 0.131 | 0.548 | 0.714 | 1.000 |
| graph-only · structure→structure | 0.131 | 0.393 | 0.488 | 1.000 |
| unified · structure→structure | 0.107 | 0.310 | 0.357 | 0.833 |
| unified · structure->image | 0.667 | 1.000 | 1.000 | 0.833 |
| unified · image->structure | 0.333 | 1.000 | 1.000 | 0.611 |
| unified · structure->description | 0.000 | 0.667 | 1.000 | 0.375 |
| unified · description->structure | 0.333 | 1.000 | 1.000 | 0.567 |
| unified · structure->name | 0.000 | 0.667 | 0.667 | 0.256 |
| unified · name->structure | 0.333 | 0.667 | 0.667 | 0.424 |
| OCSR specialist · image→structure | R@1 1.000 | R@5 1.000 | — | — |

OCSR canonical match rate: 0.333；valid SMILES: 1.000

## unseen_scaffold_test

| 方法/方向 | R@1 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| fingerprint · structure→structure | 0.333 | 1.000 | 1.000 | 1.000 |
| graph-only · structure→structure | 0.333 | 1.000 | 1.000 | 1.000 |
| unified · structure→structure | 0.333 | 1.000 | 1.000 | 1.000 |
| unified · structure->image | 0.000 | 0.000 | 0.000 | 0.045 |
| unified · image->structure | 0.000 | 0.000 | 0.000 | 0.041 |
| unified · structure->description | 0.000 | 0.000 | 0.000 | 0.047 |
| unified · description->structure | 0.000 | 0.000 | 0.000 | 0.041 |
| unified · structure->name | 0.000 | 0.000 | 0.000 | 0.060 |
| unified · name->structure | 0.000 | 0.000 | 0.000 | 0.048 |
| OCSR specialist · image→structure | R@1 1.000 | R@5 1.000 | — | — |

OCSR canonical match rate: 1.000；valid SMILES: 1.000

## 说明

- entity_test 的骨架在 entity train 出现过，因此它不是未见骨架评测。
- unseen_scaffold_test 由 scaffold_split.train（19 实体）从随机初始化重训图编码器 60 epoch + 对齐 500 epoch；scaffold_split.test 的 4 个 xanthine 骨架未出现在训练中。
- 这些是 3/4 个 query 的极小样本，不作显著性/泛化结论。
