# 多任务联合训练与知识关联

共享图编码器（120,971 参数），同时训练相似度排序、结构属性识别与分子-知识卡匹配。

## 测试集结果（3 个留出实体）

- 相似度排序（同骨架，self masked）：R@1=0.131 / R@5=0.571 / R@10=0.810 / MRR=1.000；训练前图编码器为 R@1=0.131 / R@5=0.393 / R@10=0.488 / MRR=1.000。
- 局部结构属性：功能团 F1=1.000，mae=0.023。
- 分子→知识卡检索：R@1=0.000 / R@5=0.333 / R@10=0.667 / MRR=0.250

完整 all/val/test 指标、before 基线与配置见 `reports/multitask_knowledge.json`。

## 知识查找示例

`reports/knowledge_lookup_examples.json` 保存了 Aspirin/Caffeine/D-Glucose 的SMILES→知识记录：物化性质、BioAssay 活性汇总/样例、文献引用计数/样例与专利标识。

## 限制

- 28 个种子实体，val/test 各 3 个；不能据此外推泛化。
- BioAssay 活性来自 assaysummary 行级汇总；专利是 PUG-View 列出的标识，非完整专利计数。
