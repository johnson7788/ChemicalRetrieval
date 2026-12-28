# V4 C3 独立相关性评测（数据审计 + 弱诊断）

脚本：`scripts/audit_v4_independent_relevance.py`；报告：
`reports/v4_independent_relevance_audit.json`、`reports/v4_independent_relevance_eval.json`。

## 现有逐分子标签够不够？

`knowledge_10k_rich.json` 有 10,000 条：

- 6,758 条有 `n_assay_rows>0`；5,005 条有 active assay 样本；共 13,096 个 active 样本、
  4,351 个唯一 assay（1,294 个有≥2 active，292,977 对 active 链接）。
- `outcome_counts` 合计：Inactive 3,332,649 / Unspecified 568,684 / Inconclusive 455,772
  / Active 307,452 / Probe 2。
- **缺口**：没有逐分子逐 assay 的 outcome 表；`outcome_counts` 只有总数，`active_assay_samples`
  只有 active 行的 (aid, assay_name)，没有每条 assay 的 inactive/无效/全零信息。

因此无法从本地摘要建立完整 independent gold benchmark；已记录缺口。下一步若补数据，需抓
逐 assay 的 PubChem BioAssay 表或 ChEMBL activity，保留追溯 ID。

## 弱诊断：同 active-assay link（不是完整 benchmark）

- query = V4 val 中有 active assay 的 462 个实体；有≥1 个同 assay 其他候选的 400 个作为
  usable query；候选池 = 5,005 个 active-rich 实体（mean positives 84.43，self 排除）。
- positive = 至少共享一个 active assay；标签来自 PubChem assay，不是 Morgan 定义。

| 模型 | R@1 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Morgan Tanimoto | .1575 | .3650 | .4600 | .2397 |
| GINE+SupCon | .1650 | .3175 | .3725 | .2272 |
| B3 finetune | .1600 | .3400 | .4075 | .2337 |

差异很小且 labels active-only，**不能**据此宣称任一模型在活性检索上胜出。该表与同骨架
指标分表报告，只能作为后续完整活动基准的初期信号。
