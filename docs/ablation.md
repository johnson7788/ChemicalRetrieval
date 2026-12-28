# 逐项消融（第 11–12 周）

脚本：`scripts/train_ablation.py`、`src/chemretrieval/training/ablation.py`；
报告：`reports/ablation.{json,md}`；checkpoint：`artifacts/ablation/*.pt`。

## 设置

以 full = 共享融合主干 + 局部结构约束 + 反应辅助对齐 + 困难负例 margin；
其余四个变体各只移除一个组件。所有变体：

- 从同一 `artifacts/graph_pretrain/graph.pt` 图权重开始，seed=42，500 epoch；
- train 22 / val 3 / test 3（entity_split）；
- test 指标为六个跨模态方向（structure↔image/description/name）的宏平均；
- 反应辅助 = 共享图编码器上反应物+条件→产物 InfoNCE（364 条代表反应）；
- 困难负例 margin = 从训练集 `hard_negatives_train.json` 得到 30 个 entity-matching 负例，
  只用于跨模态实体匹配，不用于 same-scaffold 相关性标签。

## 结果（test，3 个查询）

| 变体 | test 宏平均 R@1 | test 宏平均 R@5 | test 宏平均 R@10 | ΔR@1 vs full |
| --- | ---: | ---: | ---: | ---: |
| full | 0.000 | 0.667 | 0.833 | +0.000 |
| without_shared_trunk | 0.000 | 0.778 | 0.833 | +0.000 |
| without_local_constraints | 0.056 | 0.611 | 0.667 | +0.056 |
| without_reaction_alignment | 0.000 | 0.611 | 0.722 | +0.000 |
| without_hard_negatives | 0.111 | 0.500 | 0.722 | +0.111 |

## 解读与限制

- 在只有 3 个 test 查询的情况下，一个样本的翻转就会让宏平均 R@1 变 0.167；
  所有差异 ≤0.111，**没有可靠证据表明这些组件带来收益**。
- full 没有超过早先的 whole-molecule-only 对齐模型（test 宏 R@1 0.278），
  说明将反应/困难负例/约束同时叠加没有自动改善统一模型；full 训练 loss 不低，
  小样本混合训练可能互相干扰，不能把差异归因给单一组件。
- 该消融的正面价值是：组件可开/关、同种子同轮数、报告可复现；负面/不显著结果同样保留。
- 不应依据此结果部署“全组件模型”；需要更大 val/test 与多 seed 才有统计结论。

完整方向级指标见 `reports/ablation.json`。
