# 多任务联合训练与知识关联（第 7–8 周）

实现：`src/chemretrieval/training/multitask.py`、`src/chemretrieval/knowledge.py`；
脚本：`scripts/fetch_pubchem_knowledge.py`、`scripts/train_multitask.py`；
报告：`reports/multitask_knowledge.{json,md}`、`reports/knowledge_lookup_examples.json`。

## 知识卡

为 28 个种子实体抓取 PubChem 知识摘要（`data/sample/knowledge.json`）：

- properties：XLogP、TPSA、HBD、HBA、rotatable bonds、formula、MW、IUPAC；
- bioactivity：`assaysummary` 行级统计（n_assay_rows、outcome_counts、active assay samples）；
- literature：PUG-View Literature 引用条数与引用样例；
- patents：PUG-View 列出的专利标识（不是完整专利计数；15/28 实体为 0）。

`KnowledgeStore.lookup_by_smiles(smiles, engine)` 用精确结构索引解析实体后返回
上述全部字段；无效输入、未知结构或无知识卡返回明确 `found=false`。
`reports/knowledge_lookup_examples.json` 含 Aspirin / Caffeine / D-Glucose 的实际样例
（Aspirin：6201 BioAssay 行、160 active、9 条文献引用、14 个专利标识）。

## 联合模型

- 共享分子图编码器来自 `artifacts/graph_pretrain/graph.pt`（hidden 64）。
- 三个任务头同时训练，损失权重 similarity=1.0、attribute=0.5、knowledge=1.0：
  1. **相似性排序**：同 scaffold 正例的 supervised contrastive（温度 0.2）；
  2. **局部结构语义识别**：预测 25 维结构属性（元素占比、键类型占比、12 种官能团）；
  3. **知识关联**：分子向量与知识卡 512 维 hashing 文本向量投影后做对称 InfoNCE。
- 300 epoch、seed=42；`artifacts/multitask/multitask.pt`。

## 结果

> 2026-12-24 P0 修复后重新训练：seed 在任务头初始化前设置；训练前基线在 `model.eval()` 下计算。
> 旧的基线 0.545 / 知识 R@5 0.667 / F1 0.952 等数字已废弃，以下为修复后的当前数值。

| 任务 | 数据 | 结果 |
| --- | --- | --- |
| 相似检索（同骨架，self masked） | all 24 queries（含训练） | R@1 0.152 / R@5 0.598 / R@10 0.821 / MRR 1.0；训练前图编码器 R@10 0.565 |
| 相似检索 | test（3） | R@1 0.131 / R@5 0.571 / R@10 0.810；训练前 R@10 0.488 |
| 局部结构属性 | all 28 | 功能团 acc 1.000 / F1 1.000；全属性 MAE 0.012 |
| 局部结构属性 | test（3） | 功能团 acc 1.000 / F1 1.000 |
| 分子→知识卡检索 | all 28（含训练） | R@1 0.750 / R@5 0.857 / R@10 0.893 / MRR 0.807 |
| 分子→知识卡检索 | val（3） | R@1/R@5/R@10 = 0.000 / 0.333 / 0.333；MRR 0.114 |
| 分子→知识卡检索 | test（3） | R@1 0.000 / R@5 0.333 / R@10 0.667 / MRR 0.250 |

**结论**：相似度任务与局部结构属性在 all-24/测试查询上有可观察指标；
知识卡检索 all-28 表现高，但 held-out（val/test）很弱（test R@1 0、R@5 0.333），
**不能声称已学到可泛化的分子→知识关联**。这些数字仅有 3 个 val、3 个 test，
只是接口/任务闭环验收，不是统计证据。

## 复现

```bash
.venv/bin/python scripts/fetch_pubchem_knowledge.py
.venv/bin/python scripts/train_multitask.py --epochs 300
.venv/bin/python -m chemretrieval.cli knowledge \
  --query "CC(=O)Oc1ccccc1C(=O)O" --data data/sample
```
